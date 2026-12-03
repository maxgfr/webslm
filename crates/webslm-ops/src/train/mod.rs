//! Ops for training: matrix products against activation tensors, the
//! backward passes of the llama decoder's ops, token losses and AdamW.
//!
//! [`TrainBackend`] extends [`Backend`] with what a backward pass needs.
//! Trainable weights (LoRA factors, dense deltas) and the frozen weights
//! gradients flow through are plain f32 activation tensors
//! ([`Backend::Tensor`]), so every product is a [`TrainBackend::gemm`]
//! between two tensors with optional transposes: `x · Wᵀ` forward, `dy · W`
//! for the gradient of the input and `dyᵀ · x` for the gradient of a weight.
//!
//! Ops follow the conventions of [`Backend`]: row-major `[rows, cols]` f32
//! tensors, heads as contiguous column blocks, every op returning new
//! tensors. Token ids passed as tensors (loss targets, teacher supports)
//! are stored as f32, exact below 2²⁴.
//!
//! RoPE needs no backward op: the transpose of a rotation by `θ` is the
//! rotation by `-θ`, which is [`Backend::rope`] with negated frequencies
//! ([`rope_transpose`]). Residual connections are [`Backend::add`].
//!
//! [`reference`] holds scalar implementations (f64 accumulation) and
//! [`conformance`] checks a backend against them; the reference backward
//! passes are themselves checked against finite differences of the
//! reference forward ops.

use crate::{Backend, Rope};

pub mod conformance;
pub mod reference;

/// Causal multi-head attention over a batch of equally long sequences,
/// stacked by rows (`rows = sequences · seq_len`): row `r` belongs to
/// sequence `r / seq_len` and attends to the rows of its sequence up to
/// itself. Grouped-query attention: key/value head `g` serves query heads
/// `g · num_heads / num_kv_heads ..` (the `repeat_interleave` layout of
/// `transformers`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CausalAttention {
    /// Query heads.
    pub num_heads: usize,
    /// Key/value heads (dividing `num_heads`).
    pub num_kv_heads: usize,
    /// Size of one head.
    pub head_dim: usize,
    /// Rows of one sequence.
    pub seq_len: usize,
    /// Score scale, usually `1 / sqrt(head_dim)`.
    pub scale: f32,
}

impl CausalAttention {
    /// Whether `q` (`[rows, num_heads * head_dim]`) and `k`, `v` (`[rows,
    /// num_kv_heads * head_dim]`) shapes fit these parameters.
    pub fn check(&self, q: [usize; 2], k: [usize; 2], v: [usize; 2]) -> bool {
        self.num_heads > 0
            && self.num_kv_heads > 0
            && self.num_heads.is_multiple_of(self.num_kv_heads)
            && self.head_dim > 0
            && self.seq_len > 0
            && q[0].is_multiple_of(self.seq_len)
            && q[1] == self.num_heads * self.head_dim
            && k == [q[0], self.num_kv_heads * self.head_dim]
            && v == k
    }
}

/// The teacher distribution of [`TrainBackend::token_loss`].
#[derive(Debug, Clone, Copy)]
pub enum Teacher<'a, T> {
    /// No distillation term.
    None,
    /// The `k` most probable tokens of the teacher and their
    /// probabilities, both `[rows, k]` (ids stored as f32, distinct within
    /// a row). The rest of the vocabulary is one tail bucket holding the
    /// remaining mass: the KL divergence of the two distributions coarsened
    /// to those `k` tokens and the tail, exact when `k` covers the
    /// vocabulary (see [`reference::coarse_kl`]).
    TopK {
        /// Token ids, `[rows, k]`.
        ids: &'a T,
        /// Their teacher probabilities, `[rows, k]`.
        probs: &'a T,
    },
    /// The teacher's logits over the whole vocabulary, `[rows, vocab]`.
    Logits(&'a T),
}

/// One AdamW update ([`TrainBackend::adamw`]), the formulas of
/// `torch.optim.AdamW`: `p ← p · (1 - lr · weight_decay)`, `m ← β₁ m + (1 -
/// β₁) g`, `v ← β₂ v + (1 - β₂) g²`, then `p ← p - lr / (1 - β₁ᵗ) · m /
/// (sqrt(v) / sqrt(1 - β₂ᵗ) + ε)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWStep {
    /// Learning rate of this step.
    pub lr: f32,
    /// β₁.
    pub beta1: f32,
    /// β₂.
    pub beta2: f32,
    /// ε.
    pub eps: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Step number `t`, from 1.
    pub step: u32,
}

impl AdamWStep {
    /// `1 - β₁ᵗ` and `sqrt(1 - β₂ᵗ)`, computed in f64.
    pub fn bias_corrections(&self) -> (f32, f32) {
        let t = i32::try_from(self.step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - f64::from(self.beta1).powi(t);
        let bc2 = 1.0 - f64::from(self.beta2).powi(t);
        (bc1 as f32, bc2.sqrt() as f32)
    }
}

/// The RoPE whose rotation is the transpose (the inverse) of `rope`'s:
/// the same rotation by `-θ`, so `rope(dy, positions, &rope_transpose(r))`
/// is the gradient of the input of `rope(x, positions, r)`.
pub fn rope_transpose(rope: &Rope) -> Rope {
    let mut t = rope.clone();
    for f in &mut t.inv_freq {
        *f = -*f;
    }
    t
}

/// Three tensors returned together (gradients of `q`, `k`, `v`; a
/// parameter and its moments).
pub type Three<T> = (T, T, T);

/// A [`Backend`] that can run a backward pass.
pub trait TrainBackend: Backend {
    /// `op(a) · op(b)`, where `op(x)` is `x` or, with the flag set, `xᵀ`:
    /// `op(a)` is `[m, k]`, `op(b)` `[k, n]`, the result `[m, n]`. A linear
    /// layer `x · Wᵀ` is `gemm(x, w, false, true)`, the gradient of its
    /// input `gemm(dy, w, false, false)` and of its weight `gemm(dy, x,
    /// true, false)`.
    fn gemm(
        &self,
        a: &Self::Tensor,
        b: &Self::Tensor,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Rows `ids` of `table` (`[vocab, dim]`): `[ids.len(), dim]`.
    fn gather_rows(&self, table: &Self::Tensor, ids: &[u32]) -> Result<Self::Tensor, Self::Error>;

    /// `s · x`.
    fn scale(&self, x: &Self::Tensor, s: f32) -> Result<Self::Tensor, Self::Error>;

    /// The gradient of the input of [`Backend::rms_norm`] (without unit
    /// offset) over groups of `weight.len()` columns, given the gradient
    /// `dy` of its output.
    fn rms_norm_backward(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        dy: &Self::Tensor,
        eps: f32,
    ) -> Result<Self::Tensor, Self::Error>;

    /// The gradients of `gate` and `up` of [`Backend::swiglu`], given the
    /// gradient `dy` of its output.
    fn swiglu_backward(
        &self,
        gate: &Self::Tensor,
        up: &Self::Tensor,
        dy: &Self::Tensor,
    ) -> Result<(Self::Tensor, Self::Tensor), Self::Error>;

    /// Causal attention of a batch of sequences (see [`CausalAttention`]):
    /// the output `[rows, num_heads * head_dim]` and the log-sum-exp of
    /// each row's scaled scores per head, `[rows, num_heads]`, which the
    /// backward pass uses to recompute the attention weights instead of
    /// storing them.
    fn causal_attention(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        params: &CausalAttention,
    ) -> Result<(Self::Tensor, Self::Tensor), Self::Error>;

    /// The gradients of `q`, `k` and `v` of [`TrainBackend::causal_attention`],
    /// given its output `o`, log-sum-exp `lse` and the gradient `d_o` of
    /// the output. The attention weights are recomputed, never stored.
    #[allow(clippy::too_many_arguments)]
    fn causal_attention_backward(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        o: &Self::Tensor,
        lse: &Self::Tensor,
        d_o: &Self::Tensor,
        params: &CausalAttention,
    ) -> Result<Three<Self::Tensor>, Self::Error>;

    /// Per-token losses of `logits` (`[rows, vocab]`) and their gradient.
    ///
    /// `targets` (`[rows, 1]`) holds the next token of each row (as f32; a
    /// negative value means none) and `coefs` (`[rows, 2]`) the weight of
    /// its cross-entropy and of its KL divergence from `teacher`. Row `r`'s
    /// loss is `coefs[r, 0] · CE + coefs[r, 1] · KL(teacher ‖ student)`
    /// ([`reference::token_loss`]); a row whose two weights are zero
    /// contributes nothing and gets a zero gradient. Returns the losses
    /// `[rows, 1]` and their gradient with respect to `logits`.
    fn token_loss(
        &self,
        logits: &Self::Tensor,
        targets: &Self::Tensor,
        coefs: &Self::Tensor,
        teacher: Teacher<'_, Self::Tensor>,
    ) -> Result<(Self::Tensor, Self::Tensor), Self::Error>;

    /// One AdamW update of `param` with gradient `grad` and moments `m`,
    /// `v` (all the same shape): the new parameter and moments.
    fn adamw(
        &self,
        param: &Self::Tensor,
        grad: &Self::Tensor,
        m: &Self::Tensor,
        v: &Self::Tensor,
        step: &AdamWStep,
    ) -> Result<Three<Self::Tensor>, Self::Error>;

    /// `Σ x²` over every value, as a `[1, 1]` tensor.
    fn sum_squares(&self, x: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;
}
