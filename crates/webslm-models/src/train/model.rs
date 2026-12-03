//! The llama decoder in f32 for training: forward with optional caches,
//! backward through every op, on any [`TrainBackend`].

use webslm_ops::train::{CausalAttention, TrainBackend};
use webslm_ops::{Backend, Rope};

use crate::error::{Result, backend};

/// Linear layers of a decoder layer, in order.
pub(crate) const PROJECTIONS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
const Q: usize = 0;
const K: usize = 1;
const V: usize = 2;
const O: usize = 3;
const GATE: usize = 4;
const UP: usize = 5;
const DOWN: usize = 6;

/// How a projection is trained.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Trainable {
    /// `W + scaling · B·A`: indices of `A` and `B` in the parameter list.
    Lora { a: usize, b: usize, scaling: f32 },
    /// `W + ΔW`: index of `ΔW`.
    Dense { d: usize },
}

/// One linear layer: the frozen f32 weight, and the weight the forward
/// pass uses (`W + ΔW` for a dense delta, else `W`).
pub(crate) struct Proj<B: Backend> {
    pub base: B::Tensor,
    pub effective: B::Tensor,
    pub out_features: usize,
    pub in_features: usize,
    pub trainable: Option<Trainable>,
    /// `‖W‖²_F`, for the norm bound.
    pub base_sq_norm: f64,
    /// Module name.
    pub module: String,
}

pub(crate) struct Layer<B: Backend> {
    pub attn_norm: B::Tensor,
    pub mlp_norm: B::Tensor,
    pub proj: Vec<Proj<B>>,
}

impl<B: Backend> Layer<B> {
    fn any_trainable(&self, range: std::ops::Range<usize>) -> bool {
        self.proj[range].iter().any(|p| p.trainable.is_some())
    }

    pub fn is_trainable(&self) -> bool {
        self.any_trainable(0..7)
    }
}

/// A trainable tensor with its AdamW moments.
pub(crate) struct Param<B: Backend> {
    pub value: B::Tensor,
    pub m: B::Tensor,
    pub v: B::Tensor,
    pub shape: [usize; 2],
}

/// The frozen network.
pub(crate) struct Net<B: Backend> {
    pub embed: B::Tensor,
    /// `None`: tied to `embed`.
    pub lm_head: Option<B::Tensor>,
    pub final_norm: B::Tensor,
    pub layers: Vec<Layer<B>>,
    pub eps: f32,
    pub rope: Rope,
    pub rope_t: Rope,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub vocab: usize,
}

impl<B: Backend> Net<B> {
    pub fn lm_head(&self) -> &B::Tensor {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    /// The first layer with a trainable projection.
    pub fn first_trainable(&self) -> usize {
        self.layers
            .iter()
            .position(Layer::is_trainable)
            .unwrap_or(self.layers.len())
    }
}

/// Activations of one layer kept for its backward pass.
pub(crate) struct LayerCache<B: Backend> {
    x: B::Tensor,
    h1: B::Tensor,
    q: B::Tensor,
    k: B::Tensor,
    v: B::Tensor,
    o: B::Tensor,
    lse: B::Tensor,
    x2: B::Tensor,
    h2: B::Tensor,
    g: B::Tensor,
    u: B::Tensor,
    s: B::Tensor,
    /// `x · Aᵀ` of each LoRA projection.
    t: [Option<B::Tensor>; 7],
}

/// The network, its parameters and a batch layout, for one pass.
pub(crate) struct Pass<'a, B: TrainBackend> {
    pub b: &'a B,
    pub net: &'a Net<B>,
    pub params: &'a [Param<B>],
    /// Rows per sequence.
    pub seq_len: usize,
    /// RoPE position of each row.
    pub positions: &'a [u32],
}

/// Gradients accumulated per parameter.
pub(crate) type Grads<B> = Vec<Option<<B as Backend>::Tensor>>;

fn accumulate<B: TrainBackend>(b: &B, slot: &mut Option<B::Tensor>, g: B::Tensor) -> Result<()> {
    *slot = Some(match slot.take() {
        Some(prev) => b.add(&prev, &g).map_err(backend)?,
        None => g,
    });
    Ok(())
}

fn add_opt<B: TrainBackend>(
    b: &B,
    a: Option<B::Tensor>,
    c: Option<B::Tensor>,
) -> Result<Option<B::Tensor>> {
    Ok(match (a, c) {
        (Some(a), Some(c)) => Some(b.add(&a, &c).map_err(backend)?),
        (a, c) => a.or(c),
    })
}

impl<B: TrainBackend> Pass<'_, B> {
    fn attention(&self) -> CausalAttention {
        CausalAttention {
            num_heads: self.net.num_heads,
            num_kv_heads: self.net.num_kv_heads,
            head_dim: self.net.head_dim,
            seq_len: self.seq_len,
            scale: 1.0 / (self.net.head_dim as f32).sqrt(),
        }
    }

    /// `x · Wᵀ` (plus the LoRA term): the output and `x · Aᵀ` for LoRA.
    fn linear(
        &self,
        x: &B::Tensor,
        p: &Proj<B>,
        with_delta: bool,
    ) -> Result<(B::Tensor, Option<B::Tensor>)> {
        let b = self.b;
        let w = if with_delta { &p.effective } else { &p.base };
        let y = b.gemm(x, w, false, true).map_err(backend)?;
        match p.trainable {
            Some(Trainable::Lora { a, b: bi, scaling }) if with_delta => {
                let t = b
                    .gemm(x, &self.params[a].value, false, true)
                    .map_err(backend)?;
                let d = b
                    .gemm(&t, &self.params[bi].value, false, true)
                    .map_err(backend)?;
                let d = b.scale(&d, scaling).map_err(backend)?;
                Ok((b.add(&y, &d).map_err(backend)?, Some(t)))
            }
            _ => Ok((y, None)),
        }
    }

    /// Backward pass of [`Pass::linear`]: accumulates the gradients of the
    /// projection's parameters and returns the gradient of `x` if asked.
    fn linear_backward(
        &self,
        x: &B::Tensor,
        t: Option<&B::Tensor>,
        dy: &B::Tensor,
        p: &Proj<B>,
        need_dx: bool,
        grads: &mut Grads<B>,
    ) -> Result<Option<B::Tensor>> {
        let b = self.b;
        let mut dx = if need_dx {
            Some(b.gemm(dy, &p.effective, false, false).map_err(backend)?)
        } else {
            None
        };
        match p.trainable {
            Some(Trainable::Dense { d }) => {
                let g = b.gemm(dy, x, true, false).map_err(backend)?;
                accumulate(b, &mut grads[d], g)?;
            }
            Some(Trainable::Lora { a, b: bi, scaling }) => {
                let t = t.ok_or_else(|| {
                    crate::ModelError::InvalidTraining("missing LoRA activations".to_owned())
                })?;
                // y = s · t · Bᵀ with t = x · Aᵀ.
                let gb = b.gemm(dy, t, true, false).map_err(backend)?;
                let gb = b.scale(&gb, scaling).map_err(backend)?;
                accumulate(b, &mut grads[bi], gb)?;
                let dt = b
                    .gemm(dy, &self.params[bi].value, false, false)
                    .map_err(backend)?;
                let dt = b.scale(&dt, scaling).map_err(backend)?;
                let ga = b.gemm(&dt, x, true, false).map_err(backend)?;
                accumulate(b, &mut grads[a], ga)?;
                if need_dx {
                    let dxa = b
                        .gemm(&dt, &self.params[a].value, false, false)
                        .map_err(backend)?;
                    dx = add_opt(b, dx, Some(dxa))?;
                }
            }
            None => {}
        }
        Ok(dx)
    }

    /// One decoder layer; with `keep`, the activations its backward pass
    /// needs.
    pub fn layer_forward(
        &self,
        index: usize,
        x: &B::Tensor,
        with_delta: bool,
        keep: bool,
    ) -> Result<(B::Tensor, Option<LayerCache<B>>)> {
        let b = self.b;
        let layer = &self.net.layers[index];
        let eps = self.net.eps;
        let h1 = b
            .rms_norm(x, &layer.attn_norm, eps, false)
            .map_err(backend)?;
        let (q, tq) = self.linear(&h1, &layer.proj[Q], with_delta)?;
        let (k, tk) = self.linear(&h1, &layer.proj[K], with_delta)?;
        let (v, tv) = self.linear(&h1, &layer.proj[V], with_delta)?;
        let q = b
            .rope(&q, self.positions, &self.net.rope)
            .map_err(backend)?;
        let k = b
            .rope(&k, self.positions, &self.net.rope)
            .map_err(backend)?;
        let (o, lse) = b
            .causal_attention(&q, &k, &v, &self.attention())
            .map_err(backend)?;
        let (a, to) = self.linear(&o, &layer.proj[O], with_delta)?;
        let x2 = b.add(x, &a).map_err(backend)?;
        let h2 = b
            .rms_norm(&x2, &layer.mlp_norm, eps, false)
            .map_err(backend)?;
        let (g, tg) = self.linear(&h2, &layer.proj[GATE], with_delta)?;
        let (u, tu) = self.linear(&h2, &layer.proj[UP], with_delta)?;
        let s = b.swiglu(&g, &u).map_err(backend)?;
        let (m, td) = self.linear(&s, &layer.proj[DOWN], with_delta)?;
        let y = b.add(&x2, &m).map_err(backend)?;
        let cache = keep.then(|| LayerCache {
            x: x.clone(),
            h1,
            q,
            k,
            v,
            o,
            lse,
            x2,
            h2,
            g,
            u,
            s,
            t: [tq, tk, tv, to, tg, tu, td],
        });
        Ok((y, cache))
    }

    /// Backward pass of one layer from its cache: accumulates the
    /// parameter gradients and returns the gradient of the layer's input
    /// when `need_dx`.
    pub fn layer_backward(
        &self,
        index: usize,
        c: &LayerCache<B>,
        dy: &B::Tensor,
        need_dx: bool,
        grads: &mut Grads<B>,
    ) -> Result<Option<B::Tensor>> {
        let b = self.b;
        let layer = &self.net.layers[index];
        let eps = self.net.eps;
        let attn_trainable = layer.any_trainable(Q..GATE);
        let need_mlp_dx = need_dx || attn_trainable;
        let gate_up_trainable = layer.any_trainable(GATE..DOWN);

        // MLP: y = x2 + down(swiglu(gate(h2), up(h2))).
        let ds = self.linear_backward(
            &c.s,
            c.t[DOWN].as_ref(),
            dy,
            &layer.proj[DOWN],
            gate_up_trainable || need_mlp_dx,
            grads,
        )?;
        let Some(ds) = ds else {
            return Ok(None);
        };
        let (dg, du) = b.swiglu_backward(&c.g, &c.u, &ds).map_err(backend)?;
        let dh2g = self.linear_backward(
            &c.h2,
            c.t[GATE].as_ref(),
            &dg,
            &layer.proj[GATE],
            need_mlp_dx,
            grads,
        )?;
        let dh2u = self.linear_backward(
            &c.h2,
            c.t[UP].as_ref(),
            &du,
            &layer.proj[UP],
            need_mlp_dx,
            grads,
        )?;
        if !need_mlp_dx {
            return Ok(None);
        }
        let Some(dh2) = add_opt(b, dh2g, dh2u)? else {
            return Ok(None);
        };
        let dn = b
            .rms_norm_backward(&c.x2, &layer.mlp_norm, &dh2, eps)
            .map_err(backend)?;
        let dx2 = b.add(dy, &dn).map_err(backend)?;

        // Attention: x2 = x + o_proj(attention(rope(q), rope(k), v)).
        let qkv_trainable = layer.any_trainable(Q..O);
        let need_attn = need_dx || qkv_trainable;
        let d_o = self.linear_backward(
            &c.o,
            c.t[O].as_ref(),
            &dx2,
            &layer.proj[O],
            need_attn,
            grads,
        )?;
        if !need_attn {
            return Ok(None);
        }
        let Some(d_o) = d_o else {
            return Ok(None);
        };
        let (dq, dk, dv) = b
            .causal_attention_backward(&c.q, &c.k, &c.v, &c.o, &c.lse, &d_o, &self.attention())
            .map_err(backend)?;
        let dq = b
            .rope(&dq, self.positions, &self.net.rope_t)
            .map_err(backend)?;
        let dk = b
            .rope(&dk, self.positions, &self.net.rope_t)
            .map_err(backend)?;
        let mut dh1 = None;
        for (i, d) in [(Q, &dq), (K, &dk), (V, &dv)] {
            let part =
                self.linear_backward(&c.h1, c.t[i].as_ref(), d, &layer.proj[i], need_dx, grads)?;
            dh1 = add_opt(b, dh1, part)?;
        }
        if !need_dx {
            return Ok(None);
        }
        let Some(dh1) = dh1 else {
            return Ok(Some(dx2));
        };
        let dn = b
            .rms_norm_backward(&c.x, &layer.attn_norm, &dh1, eps)
            .map_err(backend)?;
        Ok(Some(b.add(&dx2, &dn).map_err(backend)?))
    }
}
