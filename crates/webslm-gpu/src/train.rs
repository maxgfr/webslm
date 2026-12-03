//! [`TrainBackend`] on WebGPU.
//!
//! Kernels (`src/shaders/train_*.wgsl`): a register-tiled f32 matrix
//! product with either operand transposed; causal attention with one thread
//! per (row, head) and an online softmax, keeping the log-sum-exp; its
//! backward pass in two kernels (queries, then keys and values) that
//! recompute the attention weights; RMSNorm and SwiGLU backward passes;
//! per-token losses with one workgroup per row; AdamW; a two-pass sum of
//! squares. Like every op of the backend they are recorded lazily and run
//! at the next read.

use webslm_ops::train::{AdamWStep, CausalAttention, Teacher, TrainBackend};

use crate::runtime::Bind;
use crate::{GpuBackend, GpuError, GpuTensor, Read, Uniform, Write, shape_error, to_u32, u32s};

/// Head sizes the attention kernels are specialized for (registers hold a
/// head); others are refused.
const MAX_HEAD_DIM: usize = 256;

impl GpuBackend {
    fn check_attention(
        op: &'static str,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        p: &CausalAttention,
    ) -> Result<(), GpuError> {
        if !p.check(q.shape, k.shape, v.shape) {
            return Err(shape_error(
                op,
                format!(
                    "q {:?}, k {:?}, v {:?} for {} heads, {} kv heads of {}, sequences of {}",
                    q.shape, k.shape, v.shape, p.num_heads, p.num_kv_heads, p.head_dim, p.seq_len
                ),
            ));
        }
        if p.head_dim > MAX_HEAD_DIM {
            return Err(GpuError::Unsupported(format!(
                "training attention with heads of {} (at most {MAX_HEAD_DIM})",
                p.head_dim
            )));
        }
        Ok(())
    }

    fn attention_params(&self, rows: usize, p: &CausalAttention) -> Result<[u32; 8], GpuError> {
        Ok([
            to_u32("causal_attention", rows)?,
            p.num_heads as u32,
            p.num_kv_heads as u32,
            to_u32("causal_attention", p.seq_len)?,
            p.scale.to_bits(),
            0,
            0,
            0,
        ])
    }

    /// Records `kernel` over `threads` threads in workgroups of `wg`.
    fn threads(&self, threads: usize, wg: usize) -> [u32; 3] {
        self.rt.grid(threads.div_ceil(wg) as u64)
    }
}

impl TrainBackend for GpuBackend {
    fn gemm(
        &self,
        a: &GpuTensor,
        b: &GpuTensor,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<GpuTensor, GpuError> {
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
        let y = self.output([m, n]);
        if m == 0 || n == 0 {
            return Ok(y);
        }
        let max = self.rt.limits.max_compute_workgroups_per_dimension as usize;
        let (gx, gy) = (n.div_ceil(64), m.div_ceil(64));
        if gx > max || gy > max {
            return Err(GpuError::Unsupported(format!("a {m} x {n} product")));
        }
        let kernel = self.kernel(
            &format!("train_gemm_{transpose_a}_{transpose_b}"),
            include_str!("shaders/train_gemm.wgsl"),
            &[Read, Read, Write, Uniform],
            &[
                ("TA", transpose_a.to_string()),
                ("TB", transpose_b.to_string()),
            ],
        );
        let p = self.params(&[
            to_u32("gemm", m)?,
            to_u32("gemm", n)?,
            to_u32("gemm", k)?,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[a.bind(), b.bind(), y.bind(), Bind::Arena(p)],
            [gx as u32, gy as u32, 1],
        );
        Ok(y)
    }

    fn gather_rows(&self, table: &GpuTensor, ids: &[u32]) -> Result<GpuTensor, GpuError> {
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= table.rows()) {
            return Err(shape_error(
                "gather_rows",
                format!("id {id} >= {} rows", table.rows()),
            ));
        }
        if ids.len() > self.rt.limits.max_compute_workgroups_per_dimension as usize {
            return Err(GpuError::Unsupported(format!(
                "{} ids in one gather",
                ids.len()
            )));
        }
        let cols = table.cols();
        let y = self.output([ids.len(), cols]);
        if ids.is_empty() || cols == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            "train_gather",
            include_str!("shaders/train_gather.wgsl"),
            &[Read, Write, crate::ArenaRead, Uniform],
            &[],
        );
        let ids_slice = self.rt.stage(&u32s(ids));
        let p = self.params(&[cols as u32, ids.len() as u32, 0, 0]);
        self.rt.dispatch(
            &kernel,
            &[
                table.bind(),
                y.bind(),
                Bind::Arena(ids_slice),
                Bind::Arena(p),
            ],
            [cols.div_ceil(64) as u32, ids.len() as u32, 1],
        );
        Ok(y)
    }

    fn scale(&self, x: &GpuTensor, s: f32) -> Result<GpuTensor, GpuError> {
        let y = self.output(x.shape);
        let n = x.len();
        if n == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            "train_scale",
            include_str!("shaders/train_scale.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[to_u32("scale", n)?, s.to_bits(), 0, 0]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), y.bind(), Bind::Arena(p)],
            self.threads(n, 256),
        );
        Ok(y)
    }

    fn rms_norm_backward(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        dy: &GpuTensor,
        eps: f32,
    ) -> Result<GpuTensor, GpuError> {
        let d = weight.len();
        if d == 0 || !x.cols().is_multiple_of(d) || dy.shape != x.shape {
            return Err(shape_error(
                "rms_norm_backward",
                format!("x {:?}, dy {:?}, groups of {d}", x.shape, dy.shape),
            ));
        }
        let y = self.output(x.shape);
        let groups = x.len() / d;
        if groups == 0 {
            return Ok(y);
        }
        let wg = if d >= 1024 { 256 } else { 64 };
        let kernel = self.kernel(
            &format!("train_rms_norm_backward_{wg}"),
            include_str!("shaders/train_rms_norm_backward.wgsl"),
            &[Read, Read, Read, Write, Uniform],
            &[("WG", wg.to_string())],
        );
        let p = self.params(&[
            to_u32("rms_norm_backward", d)?,
            to_u32("rms_norm_backward", groups)?,
            eps.to_bits(),
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), weight.bind(), dy.bind(), y.bind(), Bind::Arena(p)],
            self.rt.grid(groups as u64),
        );
        Ok(y)
    }

    fn swiglu_backward(
        &self,
        gate: &GpuTensor,
        up: &GpuTensor,
        dy: &GpuTensor,
    ) -> Result<(GpuTensor, GpuTensor), GpuError> {
        if gate.shape != up.shape || gate.shape != dy.shape {
            return Err(shape_error(
                "swiglu_backward",
                format!("{:?}, {:?} and {:?}", gate.shape, up.shape, dy.shape),
            ));
        }
        let dg = self.output(gate.shape);
        let du = self.output(gate.shape);
        let n = gate.len();
        if n == 0 {
            return Ok((dg, du));
        }
        let kernel = self.kernel(
            "train_swiglu_backward",
            include_str!("shaders/train_swiglu_backward.wgsl"),
            &[Read, Read, Read, Write, Write, Uniform],
            &[],
        );
        let p = self.params(&[to_u32("swiglu_backward", n)?, 0, 0, 0]);
        self.rt.dispatch(
            &kernel,
            &[
                gate.bind(),
                up.bind(),
                dy.bind(),
                dg.bind(),
                du.bind(),
                Bind::Arena(p),
            ],
            self.threads(n, 256),
        );
        Ok((dg, du))
    }

    fn causal_attention(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        p: &CausalAttention,
    ) -> Result<(GpuTensor, GpuTensor), GpuError> {
        Self::check_attention("causal_attention", q, k, v, p)?;
        let rows = q.rows();
        let o = self.output(q.shape);
        let lse = self.output([rows, p.num_heads]);
        if rows == 0 {
            return Ok((o, lse));
        }
        let kernel = self.kernel(
            &format!("train_attention_{}", p.head_dim),
            include_str!("shaders/train_attention.wgsl"),
            &[Read, Read, Read, Write, Write, Uniform],
            &[("HD", p.head_dim.to_string())],
        );
        let params = self.params(&self.attention_params(rows, p)?);
        self.rt.dispatch(
            &kernel,
            &[
                q.bind(),
                k.bind(),
                v.bind(),
                o.bind(),
                lse.bind(),
                Bind::Arena(params),
            ],
            self.threads(rows * p.num_heads, 64),
        );
        Ok((o, lse))
    }

    fn causal_attention_backward(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        o: &GpuTensor,
        lse: &GpuTensor,
        d_o: &GpuTensor,
        p: &CausalAttention,
    ) -> Result<(GpuTensor, GpuTensor, GpuTensor), GpuError> {
        Self::check_attention("causal_attention_backward", q, k, v, p)?;
        let rows = q.rows();
        if o.shape != q.shape || d_o.shape != q.shape || lse.shape != [rows, p.num_heads] {
            return Err(shape_error(
                "causal_attention_backward",
                format!(
                    "o {:?}, lse {:?}, d_o {:?} for q {:?}",
                    o.shape, lse.shape, d_o.shape, q.shape
                ),
            ));
        }
        let dq = self.output(q.shape);
        let dk = self.output(k.shape);
        let dv = self.output(v.shape);
        if rows == 0 {
            return Ok((dq, dk, dv));
        }
        let dd = self.output([rows, p.num_heads]);
        let params = self.params(&self.attention_params(rows, p)?);
        let kernel = self.kernel(
            &format!("train_attention_dq_{}", p.head_dim),
            include_str!("shaders/train_attention_dq.wgsl"),
            &[Read, Read, Read, Read, Read, Read, Write, Write, Uniform],
            &[("HD", p.head_dim.to_string())],
        );
        self.rt.dispatch(
            &kernel,
            &[
                q.bind(),
                k.bind(),
                v.bind(),
                o.bind(),
                lse.bind(),
                d_o.bind(),
                dq.bind(),
                dd.bind(),
                Bind::Arena(params),
            ],
            self.threads(rows * p.num_heads, 64),
        );
        let kernel = self.kernel(
            &format!("train_attention_dkv_{}", p.head_dim),
            include_str!("shaders/train_attention_dkv.wgsl"),
            &[Read, Read, Read, Read, Read, Read, Write, Write, Uniform],
            &[("HD", p.head_dim.to_string())],
        );
        self.rt.dispatch(
            &kernel,
            &[
                q.bind(),
                k.bind(),
                v.bind(),
                lse.bind(),
                d_o.bind(),
                dd.bind(),
                dk.bind(),
                dv.bind(),
                Bind::Arena(params),
            ],
            self.threads(rows * p.num_kv_heads, 64),
        );
        Ok((dq, dk, dv))
    }

    fn token_loss(
        &self,
        logits: &GpuTensor,
        targets: &GpuTensor,
        coefs: &GpuTensor,
        teacher: Teacher<'_, GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor), GpuError> {
        let (rows, vocab) = (logits.rows(), logits.cols());
        let (mode, ta, tb, k) = match teacher {
            Teacher::None => (0, logits, logits, 0),
            Teacher::Logits(t) => (1, t, logits, 0),
            Teacher::TopK { ids, probs } => (2, ids, probs, ids.cols()),
        };
        let bad = targets.shape != [rows, 1]
            || coefs.shape != [rows, 2]
            || (mode == 1 && ta.shape != logits.shape)
            || (mode == 2 && (ta.shape != tb.shape || ta.rows() != rows));
        if bad {
            return Err(shape_error(
                "token_loss",
                format!(
                    "logits {:?}, targets {:?}, coefs {:?}",
                    logits.shape, targets.shape, coefs.shape
                ),
            ));
        }
        let loss = self.output([rows, 1]);
        let grad = self.output(logits.shape);
        if rows == 0 || vocab == 0 {
            return Ok((loss, grad));
        }
        let kernel = self.kernel(
            &format!("train_loss_{mode}"),
            include_str!("shaders/train_loss.wgsl"),
            &[Read, Read, Read, Read, Read, Write, Write, Uniform],
            &[("TEACHER", mode.to_string())],
        );
        let p = self.params(&[
            to_u32("token_loss", rows)?,
            to_u32("token_loss", vocab)?,
            to_u32("token_loss", k)?,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[
                logits.bind(),
                targets.bind(),
                coefs.bind(),
                ta.bind(),
                tb.bind(),
                loss.bind(),
                grad.bind(),
                Bind::Arena(p),
            ],
            self.rt.grid(rows as u64),
        );
        Ok((loss, grad))
    }

    fn adamw(
        &self,
        param: &GpuTensor,
        grad: &GpuTensor,
        m: &GpuTensor,
        v: &GpuTensor,
        s: &AdamWStep,
    ) -> Result<(GpuTensor, GpuTensor, GpuTensor), GpuError> {
        if grad.shape != param.shape || m.shape != param.shape || v.shape != param.shape {
            return Err(shape_error(
                "adamw",
                format!(
                    "param {:?}, grad {:?}, m {:?}, v {:?}",
                    param.shape, grad.shape, m.shape, v.shape
                ),
            ));
        }
        let p2 = self.output(param.shape);
        let m2 = self.output(param.shape);
        let v2 = self.output(param.shape);
        let n = param.len();
        if n == 0 {
            return Ok((p2, m2, v2));
        }
        let (bc1, bc2) = s.bias_corrections();
        let kernel = self.kernel(
            "train_adamw",
            include_str!("shaders/train_adamw.wgsl"),
            &[Read, Read, Read, Read, Write, Write, Write, Uniform],
            &[],
        );
        let p = self.params(&[
            to_u32("adamw", n)?,
            (1.0 - s.lr * s.weight_decay).to_bits(),
            (s.lr / bc1).to_bits(),
            bc2.to_bits(),
            s.beta1.to_bits(),
            s.beta2.to_bits(),
            s.eps.to_bits(),
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[
                param.bind(),
                grad.bind(),
                m.bind(),
                v.bind(),
                p2.bind(),
                m2.bind(),
                v2.bind(),
                Bind::Arena(p),
            ],
            self.threads(n, 256),
        );
        Ok((p2, m2, v2))
    }

    fn sum_squares(&self, x: &GpuTensor) -> Result<GpuTensor, GpuError> {
        let n = x.len();
        let kernel = self.kernel(
            "train_sum_squares",
            include_str!("shaders/train_sum_squares.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        // Pass 0: at most 256 workgroups of partial sums; pass 1 adds them.
        let groups = n.div_ceil(256).clamp(1, 256);
        let partial = self.output([1, groups]);
        let y = self.output([1, 1]);
        let p0 = self.params(&[to_u32("sum_squares", n)?, 0, 0, 0]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), partial.bind(), Bind::Arena(p0)],
            [groups as u32, 1, 1],
        );
        let p1 = self.params(&[groups as u32, 1, 0, 0]);
        self.rt.dispatch(
            &kernel,
            &[partial.bind(), y.bind(), Bind::Arena(p1)],
            [1, 1, 1],
        );
        Ok(y)
    }
}
