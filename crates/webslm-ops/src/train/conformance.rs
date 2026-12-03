//! Checks a [`TrainBackend`] against [`reference`](super::reference), like
//! [`crate::conformance`] does for the inference ops.

use super::reference::{self, TeacherRow};
use super::{AdamWStep, CausalAttention, Teacher, TrainBackend};
use crate::conformance::{assert_close, random};

fn err<E: std::fmt::Display>(what: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{what}: {e}")
}

async fn read<B: TrainBackend>(backend: &B, t: &B::Tensor) -> Result<Vec<f32>, String> {
    backend.read(t).await.map_err(err("read"))
}

fn tensor<B: TrainBackend>(
    backend: &B,
    data: &[f32],
    shape: [usize; 2],
) -> Result<B::Tensor, String> {
    backend.tensor(data, shape).map_err(err("tensor"))
}

/// Runs every check; returns the first failure.
pub async fn run<B: TrainBackend>(backend: &B) -> Result<(), String> {
    check_gemm(backend).await?;
    check_elementwise(backend).await?;
    check_attention(backend).await?;
    check_token_loss(backend).await?;
    check_adamw(backend).await?;
    Ok(())
}

/// [`TrainBackend::gemm`] in its four transpose combinations, on shapes that
/// are and are not multiples of common tile sizes.
pub async fn check_gemm<B: TrainBackend>(backend: &B) -> Result<(), String> {
    for (m, k, n) in [
        (1, 1, 1),
        (3, 5, 7),
        (64, 64, 64),
        (70, 33, 129),
        (5, 300, 2),
    ] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let a_shape = if ta { [k, m] } else { [m, k] };
            let b_shape = if tb { [n, k] } else { [k, n] };
            let a = random(m * k, (m * 31 + k) as u64, 1.0);
            let b = random(k * n, (n * 17 + k) as u64, 1.0);
            let (expected, shape) = reference::gemm(&a, a_shape, &b, b_shape, ta, tb);
            let at = tensor(backend, &a, a_shape)?;
            let bt = tensor(backend, &b, b_shape)?;
            let c = backend.gemm(&at, &bt, ta, tb).map_err(err("gemm"))?;
            if backend.shape(&c) != shape {
                return Err(format!(
                    "gemm: shape {:?}, expected {shape:?}",
                    backend.shape(&c)
                ));
            }
            let what = format!("gemm {m}x{k}x{n} ta={ta} tb={tb}");
            assert_close(&what, &read(backend, &c).await?, &expected, 1e-4, 1e-4)?;
        }
    }
    let a = tensor(backend, &[0.0; 6], [2, 3])?;
    if backend.gemm(&a, &a, false, false).is_ok() {
        return Err("gemm: accepted mismatched inner dimensions".to_owned());
    }
    Ok(())
}

/// Gather, scale, the RMSNorm and SwiGLU backward passes and sums of
/// squares.
pub async fn check_elementwise<B: TrainBackend>(backend: &B) -> Result<(), String> {
    let table = random(7 * 5, 40, 1.0);
    let t = tensor(backend, &table, [7, 5])?;
    let ids = [6u32, 0, 3, 3];
    let g = backend.gather_rows(&t, &ids).map_err(err("gather_rows"))?;
    assert_close(
        "gather_rows",
        &read(backend, &g).await?,
        &reference::gather_rows(&table, 5, &ids),
        0.0,
        0.0,
    )?;
    if backend.gather_rows(&t, &[7]).is_ok() {
        return Err("gather_rows: accepted an id out of range".to_owned());
    }

    let x = random(9 * 40, 41, 2.0);
    let xt = tensor(backend, &x, [9, 40])?;
    let s = backend.scale(&xt, -0.25).map_err(err("scale"))?;
    let expected: Vec<f32> = x.iter().map(|v| v * -0.25).collect();
    assert_close("scale", &read(backend, &s).await?, &expected, 0.0, 0.0)?;

    let ss = backend.sum_squares(&xt).map_err(err("sum_squares"))?;
    let expected = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() as f32;
    assert_close(
        "sum_squares",
        &read(backend, &ss).await?,
        &[expected],
        1e-3,
        1e-5,
    )?;
    let big = random(300_001, 42, 1.0);
    let bt = tensor(backend, &big, [1, 300_001])?;
    let ss = backend.sum_squares(&bt).map_err(err("sum_squares"))?;
    let expected = big
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>() as f32;
    assert_close(
        "sum_squares (large)",
        &read(backend, &ss).await?,
        &[expected],
        1e-2,
        1e-5,
    )?;

    // RMSNorm backward, per row and per head.
    for d in [40, 8] {
        let w = random(d, 43, 1.0);
        let dy = random(9 * 40, 44, 1.0);
        let wt = tensor(backend, &w, [1, d])?;
        let dyt = tensor(backend, &dy, [9, 40])?;
        let dx = backend
            .rms_norm_backward(&xt, &wt, &dyt, 1e-5)
            .map_err(err("rms_norm_backward"))?;
        assert_close(
            &format!("rms_norm_backward (groups of {d})"),
            &read(backend, &dx).await?,
            &reference::rms_norm_backward(&x, &w, &dy, 1e-5),
            1e-5,
            1e-4,
        )?;
    }

    let gate = random(6 * 33, 45, 4.0);
    let up = random(6 * 33, 46, 2.0);
    let dy = random(6 * 33, 47, 1.0);
    let (gt, ut, dyt) = (
        tensor(backend, &gate, [6, 33])?,
        tensor(backend, &up, [6, 33])?,
        tensor(backend, &dy, [6, 33])?,
    );
    let (dg, du) = backend
        .swiglu_backward(&gt, &ut, &dyt)
        .map_err(err("swiglu_backward"))?;
    let (eg, eu) = reference::swiglu_backward(&gate, &up, &dy);
    assert_close(
        "swiglu_backward gate",
        &read(backend, &dg).await?,
        &eg,
        1e-6,
        1e-4,
    )?;
    assert_close(
        "swiglu_backward up",
        &read(backend, &du).await?,
        &eu,
        1e-6,
        1e-4,
    )?;
    Ok(())
}

/// Causal attention and its backward pass: grouped-query and multi-head,
/// one and several sequences, head sizes of 64 and an odd one.
pub async fn check_attention<B: TrainBackend>(backend: &B) -> Result<(), String> {
    for (heads, kv_heads, head_dim, seq_len, seqs) in [
        (4, 2, 8, 5, 3),
        (2, 2, 64, 33, 2),
        (6, 1, 12, 1, 4),
        (3, 3, 5, 70, 1),
    ] {
        let p = CausalAttention {
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            seq_len,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        let rows = seq_len * seqs;
        let (qc, kc) = (heads * head_dim, kv_heads * head_dim);
        let seed = (heads * 100 + head_dim * 10 + seq_len) as u64;
        let q = random(rows * qc, seed, 1.0);
        let k = random(rows * kc, seed + 1, 1.0);
        let v = random(rows * kc, seed + 2, 1.0);
        let d_o = random(rows * qc, seed + 3, 1.0);
        let (eo, e_lse) = reference::causal_attention(&q, &k, &v, &p);
        let (edq, edk, edv) = reference::causal_attention_backward(&q, &k, &v, &d_o, &p);
        let qt = tensor(backend, &q, [rows, qc])?;
        let kt = tensor(backend, &k, [rows, kc])?;
        let vt = tensor(backend, &v, [rows, kc])?;
        let dot = tensor(backend, &d_o, [rows, qc])?;
        let (o, lse) = backend
            .causal_attention(&qt, &kt, &vt, &p)
            .map_err(err("causal_attention"))?;
        let what = format!("attention h{heads} kv{kv_heads} d{head_dim} t{seq_len} x{seqs}");
        assert_close(
            &format!("{what} output"),
            &read(backend, &o).await?,
            &eo,
            1e-5,
            1e-4,
        )?;
        assert_close(
            &format!("{what} lse"),
            &read(backend, &lse).await?,
            &e_lse,
            1e-5,
            1e-5,
        )?;
        let (dq, dk, dv) = backend
            .causal_attention_backward(&qt, &kt, &vt, &o, &lse, &dot, &p)
            .map_err(err("causal_attention_backward"))?;
        assert_close(
            &format!("{what} dq"),
            &read(backend, &dq).await?,
            &edq,
            1e-5,
            1e-3,
        )?;
        assert_close(
            &format!("{what} dk"),
            &read(backend, &dk).await?,
            &edk,
            1e-5,
            1e-3,
        )?;
        assert_close(
            &format!("{what} dv"),
            &read(backend, &dv).await?,
            &edv,
            1e-5,
            1e-3,
        )?;
    }
    let bad = CausalAttention {
        num_heads: 3,
        num_kv_heads: 2,
        head_dim: 4,
        seq_len: 2,
        scale: 1.0,
    };
    let t = tensor(backend, &[0.0; 24], [2, 12])?;
    let kv = tensor(backend, &[0.0; 16], [2, 8])?;
    if backend.causal_attention(&t, &kv, &kv, &bad).is_ok() {
        return Err("causal_attention: accepted heads not divisible by kv heads".to_owned());
    }
    Ok(())
}

/// Token losses with every teacher kind, mixed row weights (zero rows,
/// rows without a target) and a vocabulary that is not a multiple of a
/// workgroup.
pub async fn check_token_loss<B: TrainBackend>(backend: &B) -> Result<(), String> {
    let (rows, vocab, k) = (6, 1000, 5);
    let logits = random(rows * vocab, 50, 6.0);
    let teacher_logits = random(rows * vocab, 51, 6.0);
    let targets = [3.0f32, 999.0, -1.0, 0.0, 17.0, 5.0];
    let coefs = [
        1.0f32, 0.5, //
        0.25, 2.0, //
        1.0, 1.0, // no target: KL only
        0.0, 0.0, // contributes nothing
        1.0, 0.0, //
        0.0, 1.0,
    ];
    let mut top_ids = Vec::new();
    let mut top_probs = Vec::new();
    for r in 0..rows {
        // Distinct ids per row; probabilities summing below 1 (a tail), and
        // a zero to exercise the `p > 0` rule.
        for j in 0..k {
            top_ids.push(((r * 37 + j * 211) % vocab) as f32);
            top_probs.push([0.4f32, 0.2, 0.1, 0.05, 0.0][j]);
        }
    }
    let lt = tensor(backend, &logits, [rows, vocab])?;
    let tt = tensor(backend, &targets, [rows, 1])?;
    let ct = tensor(backend, &coefs, [rows, 2])?;
    let tlt = tensor(backend, &teacher_logits, [rows, vocab])?;
    let it = tensor(backend, &top_ids, [rows, k])?;
    let pt = tensor(backend, &top_probs, [rows, k])?;
    for kind in 0..3 {
        let teacher = match kind {
            0 => Teacher::None,
            1 => Teacher::Logits(&tlt),
            _ => Teacher::TopK {
                ids: &it,
                probs: &pt,
            },
        };
        let (loss, grad) = backend
            .token_loss(&lt, &tt, &ct, teacher)
            .map_err(err("token_loss"))?;
        let mut el = Vec::new();
        let mut eg = Vec::new();
        for r in 0..rows {
            let ids: Vec<u32> = top_ids[r * k..][..k].iter().map(|&v| v as u32).collect();
            let row_teacher = match kind {
                0 => TeacherRow::None,
                1 => TeacherRow::Logits(&teacher_logits[r * vocab..][..vocab]),
                _ => TeacherRow::TopK(&ids, &top_probs[r * k..][..k]),
            };
            let (l, g) = reference::token_loss(
                &logits[r * vocab..][..vocab],
                targets[r],
                coefs[2 * r],
                coefs[2 * r + 1],
                row_teacher,
            );
            el.push(l);
            eg.extend(g);
        }
        assert_close(
            &format!("token_loss {kind} loss"),
            &read(backend, &loss).await?,
            &el,
            1e-4,
            1e-4,
        )?;
        assert_close(
            &format!("token_loss {kind} grad"),
            &read(backend, &grad).await?,
            &eg,
            1e-6,
            1e-3,
        )?;
    }
    Ok(())
}

/// AdamW, with and without weight decay, at a first and a later step.
pub async fn check_adamw<B: TrainBackend>(backend: &B) -> Result<(), String> {
    let n = 1031;
    let p = random(n, 60, 1.0);
    let g = random(n, 61, 0.1);
    let m = random(n, 62, 0.01);
    let v: Vec<f32> = random(n, 63, 0.001).iter().map(|x| x.abs()).collect();
    let (pt, gt, mt, vt) = (
        tensor(backend, &p, [1, n])?,
        tensor(backend, &g, [1, n])?,
        tensor(backend, &m, [1, n])?,
        tensor(backend, &v, [1, n])?,
    );
    for (step, wd) in [(1, 0.0), (7, 0.01)] {
        let s = AdamWStep {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: wd,
            step,
        };
        let (ep, em, ev) = reference::adamw(&p, &g, &m, &v, &s);
        let (p2, m2, v2) = backend
            .adamw(&pt, &gt, &mt, &vt, &s)
            .map_err(err("adamw"))?;
        assert_close("adamw param", &read(backend, &p2).await?, &ep, 1e-7, 1e-4)?;
        assert_close("adamw m", &read(backend, &m2).await?, &em, 1e-8, 1e-4)?;
        assert_close("adamw v", &read(backend, &v2).await?, &ev, 1e-10, 1e-4)?;
    }
    Ok(())
}
