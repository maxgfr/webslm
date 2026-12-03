//! [`TrainBackend`] on the CPU.
//!
//! Matrix products go through the f32 matmul kernels of the inference path
//! (`x · Wᵀ` with SIMD panels, split across threads): the operands of a
//! transposed product are transposed into that layout first, which costs
//! one pass over them. Attention walks each row's keys with the kernel
//! table's dot product and `axpy`, rows split across threads; losses split
//! rows the same way. Sums accumulate in f64 where a row is reduced
//! (norms, log-sum-exp over the vocabulary).

use std::sync::Mutex;

use webslm_core::{HostWeight, WeightData};
use webslm_ops::Activations;
use webslm_ops::train::{AdamWStep, CausalAttention, Teacher, TrainBackend};

use crate::{CpuBackend, CpuError, CpuTensor, kernels, parallel, shape_error};

/// `x` (`[rows, cols]`) transposed.
fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const B: usize = 32;
    let mut t = vec![0f32; x.len()];
    for r0 in (0..rows).step_by(B) {
        for c0 in (0..cols).step_by(B) {
            for r in r0..(r0 + B).min(rows) {
                for c in c0..(c0 + B).min(cols) {
                    t[c * rows + r] = x[r * cols + c];
                }
            }
        }
    }
    t
}

fn check_attention(
    op: &'static str,
    q: &CpuTensor,
    k: &CpuTensor,
    v: &CpuTensor,
    p: &CausalAttention,
) -> Result<(), CpuError> {
    if p.check(q.shape, k.shape, v.shape) {
        Ok(())
    } else {
        Err(shape_error(
            op,
            format!(
                "q {:?}, k {:?}, v {:?} for {} heads, {} kv heads of {}, sequences of {}",
                q.shape, k.shape, v.shape, p.num_heads, p.num_kv_heads, p.head_dim, p.seq_len
            ),
        ))
    }
}

/// `log Σ exp(row)`, accumulated in f64.
fn log_sum_exp(row: &[f32]) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&v| f64::from(kernels::exp(v - max))).sum();
    f64::from(max) + sum.ln()
}

/// One row of [`TrainBackend::token_loss`]: writes the gradient into
/// `grad` and returns the loss.
fn row_loss(
    logits: &[f32],
    target: f32,
    ce: f32,
    kl: f32,
    teacher: RowTeacher<'_>,
    grad: &mut [f32],
) -> f32 {
    if ce == 0.0 && kl == 0.0 {
        grad.fill(0.0);
        return 0.0;
    }
    let lse = log_sum_exp(logits) as f32;
    // q_j = exp(z_j - lse); the gradient starts as (ce + kl·[full]) q.
    let mut loss = 0f64;
    let has_target = target >= 0.0 && ce != 0.0;
    let ce_q = if has_target { ce } else { 0.0 };
    match teacher {
        RowTeacher::Logits(t) if kl != 0.0 => {
            let tlse = log_sum_exp(t) as f32;
            let mut value = 0f64;
            for ((g, &z), &tz) in grad.iter_mut().zip(logits).zip(t) {
                let lq = z - lse;
                let lp = tz - tlse;
                let (q, p) = (kernels::exp(lq), kernels::exp(lp));
                value += f64::from(p) * f64::from(lp - lq);
                *g = ce_q * q + kl * (q - p);
            }
            loss += f64::from(kl) * value;
        }
        RowTeacher::TopK(ids, probs) if kl != 0.0 => {
            // neoteny's coarse KL; see `webslm_ops::train::reference::coarse_kl`.
            let mut value = 0f64;
            let mut p_sum = 0f64;
            let mut q_sum = 0f64;
            for (&id, &pr) in ids.iter().zip(probs) {
                let lq = logits[id as usize] - lse;
                q_sum += f64::from(kernels::exp(lq));
                let p = pr.max(0.0);
                p_sum += f64::from(p);
                if p > 0.0 {
                    value += f64::from(p) * (f64::from(p.max(1e-30)).ln() - f64::from(lq));
                }
            }
            let r = (1.0 - p_sum).max(0.0);
            let raw_tail = 1.0 - q_sum;
            let q_tail = raw_tail.max(1e-12);
            let mut c = 0f64;
            if r > 1e-9 {
                value += r * (r.max(1e-30).ln() - q_tail.ln());
                if raw_tail >= 1e-12 {
                    c = r / q_tail;
                }
            }
            loss += f64::from(kl) * value;
            // dL/dlq_k = -p_k[p_k > 0] + c q_k; Σ_k = -P' + c Q.
            let positive: f64 = probs.iter().map(|&p| f64::from(p.max(0.0))).sum();
            let total = (-positive + c * q_sum) as f32;
            for (g, &z) in grad.iter_mut().zip(logits) {
                let q = kernels::exp(z - lse);
                *g = ce_q * q - kl * q * total;
            }
            for (&id, &pr) in ids.iter().zip(probs) {
                let q = kernels::exp(logits[id as usize] - lse);
                let p = pr.max(0.0);
                let gk = if p > 0.0 { -p } else { 0.0 } + (c as f32) * q;
                grad[id as usize] += kl * gk;
            }
        }
        _ => {
            for (g, &z) in grad.iter_mut().zip(logits) {
                *g = ce_q * kernels::exp(z - lse);
            }
        }
    }
    if has_target {
        let t = target as usize;
        loss += f64::from(ce) * f64::from(lse - logits[t]);
        grad[t] -= ce;
    }
    loss as f32
}

#[derive(Clone, Copy)]
enum RowTeacher<'a> {
    None,
    TopK(&'a [u32], &'a [f32]),
    Logits(&'a [f32]),
}

impl TrainBackend for CpuBackend {
    fn gemm(
        &self,
        a: &CpuTensor,
        b: &CpuTensor,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<CpuTensor, CpuError> {
        let (m, k) = if transpose_a {
            (a.cols(), a.rows())
        } else {
            (a.rows(), a.cols())
        };
        let (kb, n) = if transpose_b {
            (b.cols(), b.rows())
        } else {
            (b.rows(), b.cols())
        };
        if k != kb {
            return Err(shape_error(
                "gemm",
                format!(
                    "{:?}{} times {:?}{}",
                    a.shape,
                    if transpose_a { "ᵀ" } else { "" },
                    b.shape,
                    if transpose_b { "ᵀ" } else { "" }
                ),
            ));
        }
        // The kernels compute x · Wᵀ with x [m, k] and W [n, k].
        let x = if transpose_a {
            transpose(&a.data, a.rows(), a.cols())
        } else {
            a.data.to_vec()
        };
        let w = if transpose_b {
            b.data.to_vec()
        } else {
            transpose(&b.data, b.rows(), b.cols())
        };
        let weight = HostWeight {
            rows: n,
            cols: k,
            data: WeightData::F32(w),
        };
        let y = if k == 0 {
            vec![0f32; m * n]
        } else {
            kernels::matmul_with(self.kernels(), Activations::F32, &x, m, &weight)
        };
        Ok(CpuTensor::new(y, [m, n]))
    }

    fn gather_rows(&self, table: &CpuTensor, ids: &[u32]) -> Result<CpuTensor, CpuError> {
        let dim = table.cols();
        let mut out = Vec::with_capacity(ids.len() * dim);
        for &id in ids {
            if id as usize >= table.rows() {
                return Err(shape_error(
                    "gather_rows",
                    format!("id {id} >= {} rows", table.rows()),
                ));
            }
            out.extend_from_slice(&table.data[id as usize * dim..][..dim]);
        }
        Ok(CpuTensor::new(out, [ids.len(), dim]))
    }

    fn scale(&self, x: &CpuTensor, s: f32) -> Result<CpuTensor, CpuError> {
        Ok(CpuTensor::new(
            x.data.iter().map(|v| v * s).collect(),
            x.shape,
        ))
    }

    fn rms_norm_backward(
        &self,
        x: &CpuTensor,
        weight: &CpuTensor,
        dy: &CpuTensor,
        eps: f32,
    ) -> Result<CpuTensor, CpuError> {
        let d = weight.data.len();
        if d == 0 || !x.cols().is_multiple_of(d) || dy.shape != x.shape {
            return Err(shape_error(
                "rms_norm_backward",
                format!("x {:?}, dy {:?}, groups of {d}", x.shape, dy.shape),
            ));
        }
        let mut dx = vec![0f32; x.data.len()];
        let cols = x.cols();
        crate::par_rows(&mut dx, cols, 8, |first, rows| {
            let base = first * cols;
            for (gi, out) in rows.chunks_exact_mut(d).enumerate() {
                let xs = &x.data[base + gi * d..][..d];
                let dys = &dy.data[base + gi * d..][..d];
                let mean = kernels::sum_squares(xs) / d as f64;
                let inv = 1.0 / (mean + f64::from(eps)).sqrt();
                let dot: f64 = xs
                    .iter()
                    .zip(dys)
                    .zip(weight.data.iter())
                    .map(|((&a, &g), &w)| f64::from(a) * f64::from(g * w))
                    .sum();
                let c = (inv * inv * inv * dot / d as f64) as f32;
                let inv = inv as f32;
                for (((o, &xv), &g), &w) in out.iter_mut().zip(xs).zip(dys).zip(weight.data.iter())
                {
                    *o = inv * (g * w) - xv * c;
                }
            }
        });
        Ok(CpuTensor::new(dx, x.shape))
    }

    fn swiglu_backward(
        &self,
        gate: &CpuTensor,
        up: &CpuTensor,
        dy: &CpuTensor,
    ) -> Result<(CpuTensor, CpuTensor), CpuError> {
        if gate.shape != up.shape || gate.shape != dy.shape {
            return Err(shape_error(
                "swiglu_backward",
                format!("{:?}, {:?} and {:?}", gate.shape, up.shape, dy.shape),
            ));
        }
        let n = gate.data.len();
        let mut dg = Vec::with_capacity(n);
        let mut du = Vec::with_capacity(n);
        for ((&g, &u), &d) in gate.data.iter().zip(up.data.iter()).zip(dy.data.iter()) {
            let s = 1.0 / (1.0 + kernels::exp(-g));
            du.push(d * g * s);
            dg.push(d * u * s * (1.0 + g * (1.0 - s)));
        }
        Ok((
            CpuTensor::new(dg, gate.shape),
            CpuTensor::new(du, gate.shape),
        ))
    }

    fn causal_attention(
        &self,
        q: &CpuTensor,
        k: &CpuTensor,
        v: &CpuTensor,
        p: &CausalAttention,
    ) -> Result<(CpuTensor, CpuTensor), CpuError> {
        check_attention("causal_attention", q, k, v, p)?;
        let kernels = self.kernels();
        let (h, d, t) = (p.num_heads, p.head_dim, p.seq_len);
        let (qc, kc) = (h * d, p.num_kv_heads * d);
        let group = h / p.num_kv_heads;
        let rows = q.rows();
        // Each row writes its output then its log-sum-exp per head.
        let width = qc + h;
        let mut out = vec![0f32; rows * width];
        parallel::for_each_chunk(&mut out, width, t * qc, |first, chunk| {
            let mut s = vec![0f32; t];
            for (r, row) in chunk.chunks_exact_mut(width).enumerate() {
                let i = first + r;
                let start = i - i % t;
                let n = i - start + 1;
                let (o, lse) = row.split_at_mut(qc);
                for head in 0..h {
                    let g = head / group;
                    let qi = &q.data[i * qc + head * d..][..d];
                    for (j, sj) in s[..n].iter_mut().enumerate() {
                        let kj = &k.data[(start + j) * kc + g * d..][..d];
                        *sj = (kernels.dot)(qi, kj) * p.scale;
                    }
                    let max = s[..n].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for sj in &mut s[..n] {
                        *sj = kernels::exp(*sj - max);
                        sum += *sj;
                    }
                    let oh = &mut o[head * d..][..d];
                    for (j, &e) in s[..n].iter().enumerate() {
                        let vj = &v.data[(start + j) * kc + g * d..][..d];
                        (kernels.axpy)(e / sum, vj, oh);
                    }
                    lse[head] = max + sum.ln();
                }
            }
        });
        let mut o = Vec::with_capacity(rows * qc);
        let mut lse = Vec::with_capacity(rows * h);
        for row in out.chunks_exact(width) {
            o.extend_from_slice(&row[..qc]);
            lse.extend_from_slice(&row[qc..]);
        }
        Ok((CpuTensor::new(o, q.shape), CpuTensor::new(lse, [rows, h])))
    }

    fn causal_attention_backward(
        &self,
        q: &CpuTensor,
        k: &CpuTensor,
        v: &CpuTensor,
        o: &CpuTensor,
        lse: &CpuTensor,
        d_o: &CpuTensor,
        p: &CausalAttention,
    ) -> Result<(CpuTensor, CpuTensor, CpuTensor), CpuError> {
        check_attention("causal_attention_backward", q, k, v, p)?;
        let (h, d, t) = (p.num_heads, p.head_dim, p.seq_len);
        if o.shape != q.shape || d_o.shape != q.shape || lse.shape != [q.rows(), h] {
            return Err(shape_error(
                "causal_attention_backward",
                format!(
                    "o {:?}, lse {:?}, d_o {:?} for q {:?}",
                    o.shape, lse.shape, d_o.shape, q.shape
                ),
            ));
        }
        let kernels = self.kernels();
        let (qc, kc) = (h * d, p.num_kv_heads * d);
        let group = h / p.num_kv_heads;
        let rows = q.rows();
        // D_i = dO_i · O_i per head.
        let mut dd = vec![0f32; rows * h];
        for (i, dr) in dd.chunks_exact_mut(h).enumerate() {
            for (head, dv) in dr.iter_mut().enumerate() {
                let off = i * qc + head * d;
                *dv = (kernels.dot)(&d_o.data[off..][..d], &o.data[off..][..d]);
            }
        }
        let prob = |i: usize, head: usize, j: usize| {
            let g = head / group;
            let s = (kernels.dot)(
                &q.data[i * qc + head * d..][..d],
                &k.data[j * kc + g * d..][..d],
            ) * p.scale;
            kernels::exp(s - lse.data[i * h + head])
        };
        // dQ, one query row per item.
        let mut dq = vec![0f32; rows * qc];
        parallel::for_each_chunk(&mut dq, qc, t * qc * 2, |first, chunk| {
            for (r, row) in chunk.chunks_exact_mut(qc).enumerate() {
                let i = first + r;
                let start = i - i % t;
                for head in 0..h {
                    let g = head / group;
                    let doi = &d_o.data[i * qc + head * d..][..d];
                    let out = &mut row[head * d..][..d];
                    for j in start..=i {
                        let pij = prob(i, head, j);
                        let dp = (kernels.dot)(doi, &v.data[j * kc + g * d..][..d]);
                        let ds = pij * (dp - dd[i * h + head]) * p.scale;
                        (kernels.axpy)(ds, &k.data[j * kc + g * d..][..d], out);
                    }
                }
            }
        });
        // dK and dV, one key row per item: [dk | dv].
        let width = 2 * kc;
        let mut dkv = vec![0f32; rows * width];
        parallel::for_each_chunk(&mut dkv, width, t * qc * 2, |first, chunk| {
            for (r, row) in chunk.chunks_exact_mut(width).enumerate() {
                let j = first + r;
                let end = j - j % t + t;
                let (dk, dv) = row.split_at_mut(kc);
                for head in 0..h {
                    let g = head / group;
                    let vj = &v.data[j * kc + g * d..][..d];
                    for i in j..end {
                        let pij = prob(i, head, j);
                        let doi = &d_o.data[i * qc + head * d..][..d];
                        (kernels.axpy)(pij, doi, &mut dv[g * d..][..d]);
                        let dp = (kernels.dot)(doi, vj);
                        let ds = pij * (dp - dd[i * h + head]) * p.scale;
                        (kernels.axpy)(
                            ds,
                            &q.data[i * qc + head * d..][..d],
                            &mut dk[g * d..][..d],
                        );
                    }
                }
            }
        });
        let mut dk = Vec::with_capacity(rows * kc);
        let mut dv = Vec::with_capacity(rows * kc);
        for row in dkv.chunks_exact(width) {
            dk.extend_from_slice(&row[..kc]);
            dv.extend_from_slice(&row[kc..]);
        }
        Ok((
            CpuTensor::new(dq, q.shape),
            CpuTensor::new(dk, k.shape),
            CpuTensor::new(dv, v.shape),
        ))
    }

    fn token_loss(
        &self,
        logits: &CpuTensor,
        targets: &CpuTensor,
        coefs: &CpuTensor,
        teacher: Teacher<'_, CpuTensor>,
    ) -> Result<(CpuTensor, CpuTensor), CpuError> {
        let (rows, vocab) = (logits.rows(), logits.cols());
        let bad = targets.shape != [rows, 1]
            || coefs.shape != [rows, 2]
            || match teacher {
                Teacher::None => false,
                Teacher::Logits(t) => t.shape != logits.shape,
                Teacher::TopK { ids, probs } => ids.shape != probs.shape || ids.rows() != rows,
            };
        if bad {
            return Err(shape_error(
                "token_loss",
                format!(
                    "logits {:?}, targets {:?}, coefs {:?}",
                    logits.shape, targets.shape, coefs.shape
                ),
            ));
        }
        let top_ids: Vec<u32> = match teacher {
            Teacher::TopK { ids, .. } => ids.data.iter().map(|&v| v as u32).collect(),
            _ => Vec::new(),
        };
        if top_ids.iter().any(|&id| id as usize >= vocab) {
            return Err(shape_error("token_loss", "teacher id out of range"));
        }
        if targets
            .data
            .iter()
            .any(|&t| t >= 0.0 && t as usize >= vocab)
        {
            return Err(shape_error("token_loss", "target out of range"));
        }
        let losses = Mutex::new(vec![0f32; rows]);
        let mut grad = vec![0f32; rows * vocab];
        parallel::for_each_chunk(&mut grad, vocab, vocab * 8, |first, chunk| {
            let mut local = Vec::new();
            for (r, g) in chunk.chunks_exact_mut(vocab).enumerate() {
                let i = first + r;
                let row_teacher = match teacher {
                    Teacher::None => RowTeacher::None,
                    Teacher::Logits(t) => RowTeacher::Logits(&t.data[i * vocab..][..vocab]),
                    Teacher::TopK { probs, .. } => {
                        let k = probs.cols();
                        RowTeacher::TopK(&top_ids[i * k..][..k], &probs.data[i * k..][..k])
                    }
                };
                local.push(row_loss(
                    &logits.data[i * vocab..][..vocab],
                    targets.data[i],
                    coefs.data[2 * i],
                    coefs.data[2 * i + 1],
                    row_teacher,
                    g,
                ));
            }
            if let Ok(mut all) = losses.lock() {
                all[first..first + local.len()].copy_from_slice(&local);
            }
        });
        let losses = losses.into_inner().unwrap_or_default();
        Ok((
            CpuTensor::new(losses, [rows, 1]),
            CpuTensor::new(grad, logits.shape),
        ))
    }

    fn adamw(
        &self,
        param: &CpuTensor,
        grad: &CpuTensor,
        m: &CpuTensor,
        v: &CpuTensor,
        s: &AdamWStep,
    ) -> Result<(CpuTensor, CpuTensor, CpuTensor), CpuError> {
        if grad.shape != param.shape || m.shape != param.shape || v.shape != param.shape {
            return Err(shape_error(
                "adamw",
                format!(
                    "param {:?}, grad {:?}, m {:?}, v {:?}",
                    param.shape, grad.shape, m.shape, v.shape
                ),
            ));
        }
        let (bc1, bc2) = s.bias_corrections();
        let n = param.data.len();
        let (mut p2, mut m2, mut v2) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let decay = 1.0 - s.lr * s.weight_decay;
        let step = s.lr / bc1;
        for i in 0..n {
            let g = grad.data[i];
            let mi = s.beta1 * m.data[i] + (1.0 - s.beta1) * g;
            let vi = s.beta2 * v.data[i] + (1.0 - s.beta2) * g * g;
            let denom = vi.sqrt() / bc2 + s.eps;
            p2.push(param.data[i] * decay - step * mi / denom);
            m2.push(mi);
            v2.push(vi);
        }
        Ok((
            CpuTensor::new(p2, param.shape),
            CpuTensor::new(m2, param.shape),
            CpuTensor::new(v2, param.shape),
        ))
    }

    fn sum_squares(&self, x: &CpuTensor) -> Result<CpuTensor, CpuError> {
        let s = kernels::sum_squares(&x.data) as f32;
        Ok(CpuTensor::new(vec![s], [1, 1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_the_training_conformance_suite() {
        pollster::block_on(webslm_ops::train::conformance::run(&CpuBackend)).unwrap();
    }
}
