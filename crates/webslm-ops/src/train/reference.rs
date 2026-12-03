//! Scalar reference implementations of the [`TrainBackend`](super::TrainBackend)
//! ops on row-major f32 slices, accumulating in f64.

use super::{AdamWStep, CausalAttention};

/// `op(a) · op(b)` (see [`TrainBackend::gemm`](super::TrainBackend::gemm)):
/// `a` is stored `[a_rows, a_cols]`, `b` `[b_rows, b_cols]`. Returns the
/// product and its shape.
pub fn gemm(
    a: &[f32],
    a_shape: [usize; 2],
    b: &[f32],
    b_shape: [usize; 2],
    transpose_a: bool,
    transpose_b: bool,
) -> (Vec<f32>, [usize; 2]) {
    let (m, k) = if transpose_a {
        (a_shape[1], a_shape[0])
    } else {
        (a_shape[0], a_shape[1])
    };
    let n = if transpose_b { b_shape[0] } else { b_shape[1] };
    let at = |i: usize, t: usize| {
        if transpose_a {
            a[t * a_shape[1] + i]
        } else {
            a[i * a_shape[1] + t]
        }
    };
    let bt = |t: usize, j: usize| {
        if transpose_b {
            b[j * b_shape[1] + t]
        } else {
            b[t * b_shape[1] + j]
        }
    };
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let s: f64 = (0..k)
                .map(|t| f64::from(at(i, t)) * f64::from(bt(t, j)))
                .sum();
            c[i * n + j] = s as f32;
        }
    }
    (c, [m, n])
}

/// The gradient of the input of an RMSNorm over groups of `weight.len()`
/// columns: with `inv = 1 / sqrt(mean(x²) + eps)` and `g = w ⊙ dy`,
/// `dx = inv · g - x · inv³ · Σ(g ⊙ x) / d`.
pub fn rms_norm_backward(x: &[f32], weight: &[f32], dy: &[f32], eps: f32) -> Vec<f32> {
    let d = weight.len();
    let mut dx = vec![0f32; x.len()];
    for ((xs, dys), dxs) in x.chunks(d).zip(dy.chunks(d)).zip(dx.chunks_mut(d)) {
        let mean = xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
        let inv = 1.0 / (mean + f64::from(eps)).sqrt();
        let dot: f64 = xs
            .iter()
            .zip(dys)
            .zip(weight)
            .map(|((&xv, &g), &w)| f64::from(xv) * f64::from(g) * f64::from(w))
            .sum();
        let c = inv * inv * inv * dot / d as f64;
        for (((o, &xv), &g), &w) in dxs.iter_mut().zip(xs).zip(dys).zip(weight) {
            *o = (inv * f64::from(g) * f64::from(w) - f64::from(xv) * c) as f32;
        }
    }
    dx
}

/// The gradients of `gate` and `up` of `silu(gate) · up`.
pub fn swiglu_backward(gate: &[f32], up: &[f32], dy: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut dg = Vec::with_capacity(gate.len());
    let mut du = Vec::with_capacity(gate.len());
    for ((&g, &u), &d) in gate.iter().zip(up).zip(dy) {
        let (g, u, d) = (f64::from(g), f64::from(u), f64::from(d));
        let s = 1.0 / (1.0 + (-g).exp());
        du.push((d * g * s) as f32);
        dg.push((d * u * s * (1.0 + g * (1.0 - s))) as f32);
    }
    (dg, du)
}

/// Rows `ids` of a `[vocab, dim]` table.
pub fn gather_rows(table: &[f32], dim: usize, ids: &[u32]) -> Vec<f32> {
    ids.iter()
        .flat_map(|&id| &table[id as usize * dim..][..dim])
        .copied()
        .collect()
}

/// The scaled scores of query row `i`, head `h` against the keys of its
/// sequence up to `i`, with the index of the first key row.
fn scores(q: &[f32], k: &[f32], p: &CausalAttention, i: usize, h: usize) -> (usize, Vec<f64>) {
    let (d, qc, kc) = (
        p.head_dim,
        p.num_heads * p.head_dim,
        p.num_kv_heads * p.head_dim,
    );
    let g = h / (p.num_heads / p.num_kv_heads);
    let start = i - i % p.seq_len;
    let qi = &q[i * qc + h * d..][..d];
    let s = (start..=i)
        .map(|j| {
            let kj = &k[j * kc + g * d..][..d];
            let dot: f64 = qi
                .iter()
                .zip(kj)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            dot * f64::from(p.scale)
        })
        .collect();
    (start, s)
}

fn log_sum_exp(s: &[f64]) -> f64 {
    let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max + s.iter().map(|&v| (v - max).exp()).sum::<f64>().ln()
}

/// Causal attention of a batch of sequences: the output and the
/// log-sum-exp of the scores, `[rows, num_heads]`.
pub fn causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    p: &CausalAttention,
) -> (Vec<f32>, Vec<f32>) {
    let (h, d) = (p.num_heads, p.head_dim);
    let kc = p.num_kv_heads * d;
    let rows = q.len() / (h * d);
    let mut o = vec![0f32; q.len()];
    let mut lse = vec![0f32; rows * h];
    for i in 0..rows {
        for head in 0..h {
            let g = head / (h / p.num_kv_heads);
            let (start, s) = scores(q, k, p, i, head);
            let l = log_sum_exp(&s);
            lse[i * h + head] = l as f32;
            for e in 0..d {
                let acc: f64 = s
                    .iter()
                    .enumerate()
                    .map(|(t, &sv)| (sv - l).exp() * f64::from(v[(start + t) * kc + g * d + e]))
                    .sum();
                o[i * h * d + head * d + e] = acc as f32;
            }
        }
    }
    (o, lse)
}

/// The gradients of `q`, `k` and `v` of [`causal_attention`].
pub fn causal_attention_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_o: &[f32],
    p: &CausalAttention,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (h, d) = (p.num_heads, p.head_dim);
    let (qc, kc) = (h * d, p.num_kv_heads * d);
    let rows = q.len() / qc;
    let mut dq = vec![0f64; q.len()];
    let mut dk = vec![0f64; k.len()];
    let mut dv = vec![0f64; v.len()];
    for i in 0..rows {
        for head in 0..h {
            let g = head / (h / p.num_kv_heads);
            let (start, s) = scores(q, k, p, i, head);
            let l = log_sum_exp(&s);
            let probs: Vec<f64> = s.iter().map(|&sv| (sv - l).exp()).collect();
            let doi = &d_o[i * qc + head * d..][..d];
            // dP_j = dO_i · v_j; dS_j = P_j (dP_j - Σ_t P_t dP_t).
            let dp: Vec<f64> = (0..probs.len())
                .map(|t| {
                    let vj = &v[(start + t) * kc + g * d..][..d];
                    doi.iter()
                        .zip(vj)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum()
                })
                .collect();
            let mean: f64 = probs.iter().zip(&dp).map(|(a, b)| a * b).sum();
            for (t, (&pt, &dpt)) in probs.iter().zip(&dp).enumerate() {
                let j = start + t;
                let ds = pt * (dpt - mean) * f64::from(p.scale);
                for e in 0..d {
                    dq[i * qc + head * d + e] += ds * f64::from(k[j * kc + g * d + e]);
                    dk[j * kc + g * d + e] += ds * f64::from(q[i * qc + head * d + e]);
                    dv[j * kc + g * d + e] += pt * f64::from(doi[e]);
                }
            }
        }
    }
    let f = |x: Vec<f64>| x.into_iter().map(|v| v as f32).collect();
    (f(dq), f(dk), f(dv))
}

/// `log_softmax` of a row, in f64.
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let r: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
    let l = log_sum_exp(&r);
    r.iter().map(|v| v - l).collect()
}

/// The KL divergence `KL(p ‖ q)` of a teacher known on `ids` (`probs`)
/// with its remaining mass in one tail bucket, from the student's
/// log-probabilities `log_q`, and its gradient with respect to `log_q`
/// (one value per entry of `ids`; the tail's share is spread through the
/// `ids` entries since `q_tail = 1 - Σ q`).
///
/// This is neoteny's `coarse_kl`: `p` clamped at 0, terms only where `p >
/// 0`, `r = max(1 - Σ p, 0)`, `q_tail = max(1 - Σ q, 1e-12)`, and the tail
/// term `r (log r - log q_tail)` only when `r > 1e-9`. The gradient
/// follows PyTorch's for the clamps (it flows where the clamped value is
/// at or above the bound).
pub fn coarse_kl(probs: &[f32], ids: &[u32], log_q: &[f64]) -> (f64, Vec<f64>) {
    let lq: Vec<f64> = ids.iter().map(|&t| log_q[t as usize]).collect();
    let p: Vec<f64> = probs.iter().map(|&v| f64::from(v).max(0.0)).collect();
    let mut kl = 0.0;
    let mut grad = vec![0f64; ids.len()];
    for (j, (&pj, &lqj)) in p.iter().zip(&lq).enumerate() {
        if pj > 0.0 {
            kl += pj * (pj.max(1e-30).ln() - lqj);
            grad[j] = -pj;
        }
    }
    let r = (1.0 - p.iter().sum::<f64>()).max(0.0);
    let q_sum: f64 = lq.iter().map(|v| v.exp()).sum();
    let raw_tail = 1.0 - q_sum;
    let q_tail = raw_tail.max(1e-12);
    if r > 1e-9 {
        kl += r * (r.max(1e-30).ln() - q_tail.ln());
        if raw_tail >= 1e-12 {
            for (g, &lqj) in grad.iter_mut().zip(&lq) {
                *g += r / q_tail * lqj.exp();
            }
        }
    }
    (kl, grad)
}

/// Teacher data of one row for [`token_loss`].
#[derive(Debug, Clone, Copy)]
pub enum TeacherRow<'a> {
    /// No teacher.
    None,
    /// Top-k ids and probabilities.
    TopK(&'a [u32], &'a [f32]),
    /// Logits over the vocabulary.
    Logits(&'a [f32]),
}

/// One row of [`TrainBackend::token_loss`](super::TrainBackend::token_loss):
/// the loss `ce · CE(target) + kl · KL(teacher ‖ softmax(logits))` and its
/// gradient with respect to `logits`. `target` < 0 means no cross-entropy
/// term.
pub fn token_loss(
    logits: &[f32],
    target: f32,
    ce: f32,
    kl: f32,
    teacher: TeacherRow<'_>,
) -> (f32, Vec<f32>) {
    let mut grad = vec![0f64; logits.len()];
    if ce == 0.0 && kl == 0.0 {
        return (0.0, vec![0f32; logits.len()]);
    }
    let lq = log_softmax(logits);
    let q: Vec<f64> = lq.iter().map(|v| v.exp()).collect();
    let (ce, kl) = (f64::from(ce), f64::from(kl));
    let mut loss = 0.0;
    if target >= 0.0 && ce != 0.0 {
        let t = target as usize;
        loss += ce * -lq[t];
        for (g, &qv) in grad.iter_mut().zip(&q) {
            *g += ce * qv;
        }
        grad[t] -= ce;
    }
    if kl != 0.0 {
        match teacher {
            TeacherRow::None => {}
            TeacherRow::Logits(t) => {
                let lp = log_softmax(t);
                let value: f64 = lp.iter().zip(&lq).map(|(&a, &b)| a.exp() * (a - b)).sum();
                loss += kl * value;
                for ((g, &qv), &a) in grad.iter_mut().zip(&q).zip(&lp) {
                    *g += kl * (qv - a.exp());
                }
            }
            TeacherRow::TopK(ids, probs) => {
                let (value, glq) = coarse_kl(probs, ids, &lq);
                loss += kl * value;
                // d/dz_j of Σ_k g_k lq_k = g_j(for j in ids) - q_j Σ_k g_k.
                let total: f64 = glq.iter().sum();
                for (g, &qv) in grad.iter_mut().zip(&q) {
                    *g -= kl * qv * total;
                }
                for (&id, &gk) in ids.iter().zip(&glq) {
                    grad[id as usize] += kl * gk;
                }
            }
        }
    }
    (loss as f32, grad.into_iter().map(|v| v as f32).collect())
}

/// One AdamW update (see [`AdamWStep`]): the new parameter and moments.
pub fn adamw(
    param: &[f32],
    grad: &[f32],
    m: &[f32],
    v: &[f32],
    s: &AdamWStep,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (bc1, bc2) = s.bias_corrections();
    let mut p2 = Vec::with_capacity(param.len());
    let mut m2 = Vec::with_capacity(param.len());
    let mut v2 = Vec::with_capacity(param.len());
    for i in 0..param.len() {
        let (p, g) = (param[i], grad[i]);
        let p = p * (1.0 - s.lr * s.weight_decay);
        let mi = s.beta1 * m[i] + (1.0 - s.beta1) * g;
        let vi = s.beta2 * v[i] + (1.0 - s.beta2) * g * g;
        let denom = vi.sqrt() / bc2 + s.eps;
        p2.push(p - s.lr / bc1 * mi / denom);
        m2.push(mi);
        v2.push(vi);
    }
    (p2, m2, v2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conformance::random;

    /// Central finite difference of `f` along every input value, against
    /// the analytic gradient `grad`.
    fn check_gradient(what: &str, x: &[f32], grad: &[f32], f: impl Fn(&[f32]) -> f64, tol: f64) {
        let h = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.to_vec();
            xp[i] += h;
            let mut xm = x.to_vec();
            xm[i] -= h;
            let fd = (f(&xp) - f(&xm)) / (2.0 * f64::from(h));
            let g = f64::from(grad[i]);
            assert!(
                (fd - g).abs() <= tol * (1.0 + g.abs()),
                "{what}[{i}]: analytic {g}, finite difference {fd}"
            );
        }
    }

    /// `Σ w ⊙ y`: a scalar function of an op's output whose gradient with
    /// respect to that output is `w`.
    fn dot(y: &[f32], w: &[f32]) -> f64 {
        y.iter()
            .zip(w)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    }

    #[test]
    fn gemm_transposes() {
        let a = random(6, 1, 1.0); // [2, 3]
        let b = random(12, 2, 1.0); // [3, 4]
        let (c, shape) = gemm(&a, [2, 3], &b, [3, 4], false, false);
        assert_eq!(shape, [2, 4]);
        let at = transpose(&a, 2, 3);
        let bt = transpose(&b, 3, 4);
        let (c2, _) = gemm(&at, [3, 2], &bt, [4, 3], true, true);
        assert_eq!(c, c2);
        let (c3, _) = gemm(&a, [2, 3], &bt, [4, 3], false, true);
        assert_eq!(c, c3);
        assert_eq!(c, crate::reference::matmul(&a, &bt, 2, 3, 4));
    }

    fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut t = vec![0f32; x.len()];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = x[r * cols + c];
            }
        }
        t
    }

    #[test]
    fn rms_norm_backward_matches_finite_differences() {
        let (rows, d) = (3, 8);
        let x = random(rows * d, 3, 1.0);
        let w = random(d, 4, 1.0);
        let dy = random(rows * d, 5, 1.0);
        let dx = rms_norm_backward(&x, &w, &dy, 1e-5);
        let f = |x: &[f32]| dot(&crate::reference::rms_norm(x, &w, 1e-5, false), &dy);
        check_gradient("rms_norm", &x, &dx, f, 2e-3);
    }

    #[test]
    fn swiglu_backward_matches_finite_differences() {
        let g = random(12, 6, 3.0);
        let u = random(12, 7, 2.0);
        let dy = random(12, 8, 1.0);
        let (dg, du) = swiglu_backward(&g, &u, &dy);
        check_gradient(
            "gate",
            &g,
            &dg,
            |g| dot(&crate::reference::swiglu(g, &u), &dy),
            2e-3,
        );
        check_gradient(
            "up",
            &u,
            &du,
            |u| dot(&crate::reference::swiglu(&g, u), &dy),
            2e-3,
        );
    }

    #[test]
    fn rope_transpose_inverts_the_rotation() {
        let rope = crate::Rope::new(8, vec![1.0, 0.3, 0.05, 0.001]);
        let x = random(3 * 16, 9, 1.0);
        let positions = [0, 5, 77];
        let y = crate::reference::rope(&x, 16, &positions, &rope);
        let back = crate::reference::rope(&y, 16, &positions, &super::super::rope_transpose(&rope));
        for (a, b) in back.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5);
        }
        // And it is the gradient: <rope(x), dy> = <x, ropeᵀ(dy)>.
        let dy = random(3 * 16, 10, 1.0);
        let dx = crate::reference::rope(&dy, 16, &positions, &super::super::rope_transpose(&rope));
        assert!((dot(&y, &dy) - dot(&x, &dx)).abs() < 1e-4);
    }

    #[test]
    fn attention_backward_matches_finite_differences() {
        let p = CausalAttention {
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 3,
            seq_len: 4,
            scale: 0.6,
        };
        let rows = 8;
        let q = random(rows * 12, 11, 1.0);
        let k = random(rows * 6, 12, 1.0);
        let v = random(rows * 6, 13, 1.0);
        let d_o = random(rows * 12, 14, 1.0);
        let (dq, dk, dv) = causal_attention_backward(&q, &k, &v, &d_o, &p);
        let out = |q: &[f32], k: &[f32], v: &[f32]| dot(&causal_attention(q, k, v, &p).0, &d_o);
        check_gradient("q", &q, &dq, |x| out(x, &k, &v), 2e-3);
        check_gradient("k", &k, &dk, |x| out(&q, x, &v), 2e-3);
        check_gradient("v", &v, &dv, |x| out(&q, &k, x), 2e-3);
        // Rows of the second sequence never see the first.
        let (o, _) = causal_attention(&q, &k, &v, &p);
        let mut k2 = k.clone();
        k2[..6].iter_mut().for_each(|x| *x += 1.0);
        let (o2, _) = causal_attention(&q, &k2, &v, &p);
        assert_eq!(o[4 * 12..], o2[4 * 12..]);
    }

    #[test]
    fn token_loss_gradients_match_finite_differences() {
        let vocab = 9;
        let logits = random(vocab, 15, 2.0);
        let teacher_logits = random(vocab, 16, 2.0);
        let ids = [3u32, 0, 7];
        let probs = [0.5f32, 0.2, 0.1];
        for teacher in [
            TeacherRow::None,
            TeacherRow::Logits(&teacher_logits),
            TeacherRow::TopK(&ids, &probs),
        ] {
            let (_, grad) = token_loss(&logits, 4.0, 0.7, 1.3, teacher);
            let f = |z: &[f32]| f64::from(token_loss(z, 4.0, 0.7, 1.3, teacher).0);
            check_gradient("token_loss", &logits, &grad, f, 2e-3);
        }
        // Zero weights: nothing.
        let (loss, grad) = token_loss(&logits, 4.0, 0.0, 0.0, TeacherRow::None);
        assert_eq!(loss, 0.0);
        assert!(grad.iter().all(|&g| g == 0.0));
    }

    #[test]
    fn coarse_kl_is_exact_over_the_whole_vocabulary() {
        let logits = random(5, 17, 2.0);
        let teacher = random(5, 18, 2.0);
        let lp = log_softmax(&teacher);
        let lq = log_softmax(&logits);
        let ids: Vec<u32> = (0..5).collect();
        let probs: Vec<f32> = lp.iter().map(|v| v.exp() as f32).collect();
        let (coarse, _) = coarse_kl(&probs, &ids, &lq);
        let full: f64 = lp.iter().zip(&lq).map(|(&a, &b)| a.exp() * (a - b)).sum();
        assert!((coarse - full).abs() < 1e-6, "{coarse} vs {full}");
    }

    #[test]
    fn adamw_first_step_moves_by_the_learning_rate() {
        let s = AdamWStep {
            lr: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            step: 1,
        };
        let (p, m, v) = adamw(&[1.0, 1.0], &[2.0, -0.5], &[0.0, 0.0], &[0.0, 0.0], &s);
        // First step: m̂ / sqrt(v̂) = sign(g).
        assert!(
            (p[0] - 0.9).abs() < 1e-6 && (p[1] - 1.1).abs() < 1e-6,
            "{p:?}"
        );
        assert!((m[0] - 0.2).abs() < 1e-6);
        assert!((v[0] - 0.004).abs() < 1e-6);
    }
}
