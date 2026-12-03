//! On-device training of llama-like decoders: LoRA factors or dense deltas
//! of chosen linear layers, everything else frozen.
//!
//! [`Trainer::load`] reads a checkpoint in f32 onto any
//! [`TrainBackend`] (the CPU, or WebGPU) and creates the trainable
//! parameters ([`TrainParams`]): PEFT-style LoRA factors (`W + (α/r) B·A`,
//! `A` Kaiming-uniform and `B` zero at the start, like PEFT) or dense deltas
//! (`W + ΔW`, zero at the start) on the chosen projections (`q_proj`,
//! `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) of the
//! chosen layers. Gradients flow through the frozen weights down to the
//! lowest trainable layer; nothing below it runs backward.
//!
//! # Objective
//!
//! The data are [`Group`]s of [`Example`]s (token sequences). Every step
//! draws [`Group::batch_size`] examples from each group, and the loss is
//!
//! `Σ_groups weight_g · R_g(Σ_t w_t · (ce_g · CE_t + kl_g · KL_t))`
//!
//! where `w_t` is the example's weight of the prediction of token `t + 1`,
//! `CE_t = -log q(x_{t+1})`, `KL_t = KL(p_teacher,t ‖ q_t)` (the student
//! distribution `q`, temperature 1), and the reduction `R_g` divides by the
//! number of examples drawn ([`Reduction::Sequence`]: a sum per sequence,
//! averaged, as neoteny's night does) or by the sum of the token weights
//! ([`Reduction::Token`]). The teacher of an example ([`ExampleTeacher`])
//! is cached logits, the top-k of the teacher with the remaining mass in a
//! tail bucket (neoteny's coarse KL), or the base model itself (the frozen
//! weights without the delta, computed in the same pass).
//!
//! # Optimizer
//!
//! AdamW with `torch.optim.AdamW`'s formulas (bias correction, decoupled
//! weight decay, f32 moments), a learning rate following
//! [`Schedule`] (linear warmup, then cosine to zero by default:
//! `0.5 · lr · (1 + cos(π · step / steps))` without warmup), gradients of
//! a step summed over micro-batches ([`TrainOptions::micro_batch`]), then
//! the optional norm bound of neoteny ([`TrainOptions::max_norm_ratio`]):
//! after each step, every matrix whose `‖ΔW‖_F` exceeds `ratio · ‖W‖_F`
//! is scaled back onto the bound (`B` for LoRA, `ΔW` for dense deltas).
//!
//! # Memory
//!
//! Sequences of a micro-batch are padded to the longest and stacked by
//! rows. The forward pass keeps only the input of each trainable layer
//! (activation checkpointing per layer, [`TrainOptions::checkpointing`]);
//! the backward pass recomputes one layer at a time from its input.
//! Attention never stores its weights: the forward keeps the log-sum-exp
//! of each row and head, the backward recomputes the weights from it. The
//! logits are computed, turned into gradients and dropped a chunk of rows
//! at a time. Peak memory is the weights in f32, three copies of the
//! trainable parameters (value and moments) plus their gradients, the
//! inputs of the trainable layers and one layer's activations for one
//! micro-batch.
//!
//! # Result
//!
//! [`Trainer::delta`] reads the trained values back ([`Delta`]), which
//! export as a PEFT adapter ([`Delta::to_peft`]) that webslm applies at load
//! or later with a scale (`adapterScale`), giving `base + a · delta`.

mod delta;
mod model;

use std::collections::BTreeMap;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::{ModelConfig, WeightSource};
use webslm_ops::Backend;
use webslm_ops::train::{AdamWStep, Teacher, TrainBackend, rope_transpose};

pub use delta::{Delta, DeltaMatrix, DeltaValues, write_safetensors};
use model::{Grads, Layer, Net, PROJECTIONS, Param, Pass, Proj, Trainable};

use crate::error::{ModelError, Result, backend};

fn invalid(message: impl Into<String>) -> ModelError {
    ModelError::InvalidTraining(message.into())
}

/// How the chosen projections are trained.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrainMethod {
    /// LoRA factors of rank `rank`, scaled by `alpha / rank`.
    Lora {
        /// Rank.
        rank: usize,
        /// `lora_alpha`.
        alpha: f32,
    },
    /// A dense delta of each whole matrix.
    Full,
}

/// The trainable parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainParams {
    /// LoRA or dense deltas.
    pub method: TrainMethod,
    /// Projections to train: `q_proj`, `k_proj`, `v_proj`, `o_proj`,
    /// `gate_proj`, `up_proj`, `down_proj` (or with their `self_attn.` /
    /// `mlp.` prefix), or the groups `attention`, `mlp` and `all`.
    pub targets: Vec<String>,
    /// Layer indices to train (all when `None`).
    pub layers: Option<Vec<usize>>,
}

impl TrainParams {
    /// The projection indices the targets name.
    fn projections(&self) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        for target in &self.targets {
            let picked: Vec<usize> = match target.as_str() {
                "all" | "all-linear" => (0..7).collect(),
                "attention" | "self_attn" => (0..4).collect(),
                "mlp" => (4..7).collect(),
                name => PROJECTIONS
                    .iter()
                    .position(|p| *p == name || p.rsplit('.').next() == Some(name))
                    .map(|i| vec![i])
                    .ok_or_else(|| invalid(format!("unknown target module `{name}`")))?,
            };
            out.extend(picked);
        }
        out.sort_unstable();
        out.dedup();
        if out.is_empty() {
            return Err(invalid("no target module to train"));
        }
        Ok(out)
    }
}

/// The learning-rate schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Schedule {
    /// Linear warmup, then cosine decay to zero at the last step (the
    /// default; `transformers`' `get_cosine_schedule_with_warmup`).
    #[default]
    Cosine,
    /// Linear warmup, then linear decay to zero.
    Linear,
    /// Linear warmup, then constant.
    Constant,
}

/// AdamW hyper-parameters and the learning-rate schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimizerOptions {
    /// Peak learning rate.
    pub lr: f32,
    /// β₁ (0.9).
    pub beta1: f32,
    /// β₂ (0.999).
    pub beta2: f32,
    /// ε (1e-8).
    pub eps: f32,
    /// Decoupled weight decay (0).
    pub weight_decay: f32,
    /// Steps of linear warmup from 0 (0).
    pub warmup_steps: usize,
    /// Shape of the learning rate after the warmup.
    pub schedule: Schedule,
}

impl Default for OptimizerOptions {
    fn default() -> Self {
        Self {
            lr: 5e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            warmup_steps: 0,
            schedule: Schedule::Cosine,
        }
    }
}

impl OptimizerOptions {
    /// The learning rate of step `step` (from 0) of `steps`.
    pub fn lr_at(&self, step: usize, steps: usize) -> f32 {
        let lr = f64::from(self.lr);
        let warmup = self.warmup_steps;
        if step < warmup {
            return (lr * step as f64 / warmup.max(1) as f64) as f32;
        }
        let progress = (step - warmup) as f64 / (steps.saturating_sub(warmup)).max(1) as f64;
        let factor = match self.schedule {
            Schedule::Constant => 1.0,
            Schedule::Linear => (1.0 - progress).max(0.0),
            Schedule::Cosine => 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()),
        };
        (lr * factor) as f32
    }
}

/// Options of [`Trainer::load`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrainOptions {
    /// What to train.
    pub params: TrainParams,
    /// AdamW and the schedule.
    pub optimizer: OptimizerOptions,
    /// Steps of the run (for the schedule).
    pub steps: usize,
    /// Sequences per micro-batch: a step's batch is run this many sequences
    /// at a time and their gradients summed (`None`: as many as fit in
    /// about 4096 rows).
    pub micro_batch: Option<usize>,
    /// Keep only the input of each trainable layer and recompute its
    /// activations in the backward pass (the default), instead of keeping
    /// them all: about one more forward pass of the trainable layers per
    /// step, for a fraction of the memory.
    pub checkpointing: bool,
    /// After each step, scale every matrix with `‖ΔW‖_F > ratio · ‖W‖_F`
    /// back onto that bound (neoteny's norm anchor). `None`: no bound.
    pub max_norm_ratio: Option<f32>,
    /// Seed of the LoRA initialization and of the batch sampling.
    pub seed: u64,
    /// Starting values (a delta from an earlier run, to train further):
    /// every trained module must be in it with the same method and shape.
    /// `None`: LoRA `A` Kaiming-uniform and `B` zero, dense deltas zero.
    pub init: Option<Delta>,
}

impl TrainOptions {
    /// Options with defaults for everything but the parameters and steps.
    pub fn new(params: TrainParams, steps: usize) -> Self {
        Self {
            params,
            optimizer: OptimizerOptions::default(),
            steps,
            micro_batch: None,
            checkpointing: true,
            max_norm_ratio: None,
            seed: 0,
            init: None,
        }
    }
}

/// The teacher distribution of an example, for the KL term.
#[derive(Debug, Clone, PartialEq)]
pub enum ExampleTeacher {
    /// None (the KL weight is ignored).
    None,
    /// The `k` most probable tokens at each prediction and their
    /// probabilities, `(len - 1) · k` values each, row by row; ids
    /// distinct within a row. The remaining mass forms a tail bucket.
    TopK {
        /// Entries per prediction.
        k: usize,
        /// Token ids.
        ids: Vec<u32>,
        /// Probabilities.
        probs: Vec<f32>,
    },
    /// Logits over the whole vocabulary at each prediction, `(len - 1) ·
    /// vocab` values.
    Logits(Vec<f32>),
    /// The base model: the frozen weights without the trained delta.
    Base,
}

/// One training sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    /// Token ids (at least two): position `t` predicts `ids[t + 1]`.
    pub ids: Vec<u32>,
    /// Weight of each prediction (`ids.len() - 1` values; all 1 when
    /// `None`). Zero leaves a position out of the loss.
    pub weights: Option<Vec<f32>>,
    /// Teacher of the KL term.
    pub teacher: ExampleTeacher,
}

/// How a group's per-token losses are reduced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reduction {
    /// Sum over the tokens of each sequence, mean over the sequences drawn
    /// (neoteny's night).
    Sequence,
    /// Mean over the tokens drawn, weighted by the token weights.
    #[default]
    Token,
}

/// How examples are drawn from a group.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Sampling {
    /// With replacement, uniformly or in proportion to the weights given
    /// (one per example), from the run's seeded generator (neoteny's
    /// `random.choices`).
    #[default]
    Random,
    /// In order, wrapping around: step `s` takes examples `s · batch ..`.
    Sequential,
    /// With replacement, in proportion to these weights.
    Weighted(Vec<f32>),
}

/// A set of examples sharing a loss.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    /// The examples.
    pub examples: Vec<Example>,
    /// Examples drawn per step.
    pub batch_size: usize,
    /// Weight of the group's loss in the total.
    pub weight: f32,
    /// Weight of the cross-entropy term.
    pub ce: f32,
    /// Weight of the KL term.
    pub kl: f32,
    /// Reduction over the batch.
    pub reduction: Reduction,
    /// How examples are drawn.
    pub sampling: Sampling,
}

impl Group {
    /// A group of `examples` drawn `batch_size` at a time, cross-entropy
    /// only, token mean.
    pub fn new(examples: Vec<Example>, batch_size: usize) -> Self {
        Self {
            examples,
            batch_size,
            weight: 1.0,
            ce: 1.0,
            kl: 0.0,
            reduction: Reduction::Token,
            sampling: Sampling::Random,
        }
    }
}

/// What one step did.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    /// Step index, from 0.
    pub step: usize,
    /// Learning rate used.
    pub lr: f32,
    /// The objective before the update.
    pub loss: f32,
    /// Each group's reduced loss (before its weight).
    pub group_losses: Vec<f32>,
    /// Tokens with a non-zero weight.
    pub tokens: usize,
    /// Matrices scaled back by the norm bound.
    pub clamped: usize,
    /// `‖ΔW‖_F / ‖W‖_F` of each trained matrix after the step, by module.
    pub norm_ratios: Vec<(String, f32)>,
}

/// Rows of logits computed at once.
const LOGIT_VALUES: usize = 8 << 20;
/// Default rows of a micro-batch.
const MICRO_BATCH_ROWS: usize = 4096;

/// xorshift64*: the sampling and initialization generator.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A drawn example: its group and index.
type Item = (usize, usize);

/// Trains a delta of a llama-like model; see [the module
/// documentation](self).
pub struct Trainer<B: TrainBackend> {
    backend: B,
    net: Net<B>,
    params: Vec<Param<B>>,
    options: TrainOptions,
    groups: Vec<Group>,
    step: usize,
    rng: Rng,
    /// `transformers` module prefix (`model`).
    prefix: String,
}

impl<B: TrainBackend> std::fmt::Debug for Trainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trainer")
            .field("backend", &self.backend.name())
            .field("step", &self.step)
            .field("parameters", &self.trainable_parameters())
            .finish()
    }
}

async fn read_tensor<S: WeightSource, B: Backend>(
    checkpoint: &Checkpoint<S>,
    b: &B,
    name: &str,
) -> Result<(B::Tensor, [usize; 2], Vec<f32>)> {
    let info = checkpoint.require(name)?;
    let shape = match info.shape[..] {
        [rows, cols] => [rows, cols],
        [cols] => [1, cols],
        ref other => {
            return Err(ModelError::Weights(format!("`{name}` has shape {other:?}")));
        }
    };
    let values = checkpoint.read_f32(name).await?;
    let t = b.tensor(&values, shape).map_err(backend)?;
    Ok((t, shape, values))
}

fn sq_norm(values: &[f32]) -> f64 {
    values.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
}

impl<B: TrainBackend> Trainer<B> {
    /// Loads the model of `config` from `checkpoint` in f32 onto `backend`
    /// and creates the trainable parameters. Only llama-like checkpoints
    /// (`llama`, `mistral` without sliding window) are supported: no
    /// projection biases, no q/k norms.
    pub async fn load<S: WeightSource>(
        config: &ModelConfig,
        checkpoint: &Checkpoint<S>,
        backend: B,
        options: TrainOptions,
    ) -> Result<Self> {
        if !matches!(config.model_type.as_str(), "llama" | "mistral") {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "{} (training supports llama-like models)",
                config.model_type
            )));
        }
        let text = config.text()?;
        if text.sliding_window.is_some() && config.model_type == "mistral" {
            return Err(invalid("sliding-window attention cannot be trained"));
        }
        if options.steps == 0 {
            return Err(invalid("`steps` must be at least 1"));
        }
        let prefix = "model";
        let b = &backend;
        let (embed, embed_shape, _) =
            read_tensor(checkpoint, b, &format!("{prefix}.embed_tokens.weight")).await?;
        let [vocab, hidden] = embed_shape;
        let head_dim = text.head_dim();
        let lm_head =
            if text.tie_word_embeddings == Some(true) || !checkpoint.contains("lm_head.weight") {
                None
            } else {
                Some(read_tensor(checkpoint, b, "lm_head.weight").await?.0)
            };
        let (final_norm, _, _) =
            read_tensor(checkpoint, b, &format!("{prefix}.norm.weight")).await?;
        let projections = options.params.projections()?;
        let layer_ok = |i: usize| {
            options
                .params
                .layers
                .as_ref()
                .is_none_or(|layers| layers.contains(&i))
        };
        if let Some(layers) = &options.params.layers
            && let Some(&bad) = layers.iter().find(|&&l| l >= text.num_hidden_layers)
        {
            return Err(invalid(format!(
                "layer {bad} out of range ({} layers)",
                text.num_hidden_layers
            )));
        }
        let mut rng = Rng::new(options.seed);
        let mut params: Vec<Param<B>> = Vec::new();
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        let init: BTreeMap<&str, &DeltaMatrix> = options
            .init
            .as_ref()
            .map(|d| d.matrices.iter().map(|m| (m.module.as_str(), m)).collect())
            .unwrap_or_default();
        let mut add_param = |values: Vec<f32>, shape: [usize; 2]| -> Result<usize> {
            let zeros = vec![0f32; values.len()];
            params.push(Param {
                value: b.tensor(&values, shape).map_err(crate::error::backend)?,
                m: b.tensor(&zeros, shape).map_err(crate::error::backend)?,
                v: b.tensor(&zeros, shape).map_err(crate::error::backend)?,
                shape,
            });
            Ok(params.len() - 1)
        };
        let mut num_heads = 0;
        let mut num_kv_heads = 0;
        for i in 0..text.num_hidden_layers {
            let lp = format!("{prefix}.layers.{i}");
            for bias in ["self_attn.q_proj.bias", "self_attn.q_norm.weight"] {
                if checkpoint.contains(&format!("{lp}.{bias}")) {
                    return Err(ModelError::UnsupportedArchitecture(format!(
                        "{} with `{bias}` (training supports llama-like models)",
                        config.model_type
                    )));
                }
            }
            let (attn_norm, _, _) =
                read_tensor(checkpoint, b, &format!("{lp}.input_layernorm.weight")).await?;
            let (mlp_norm, _, _) = read_tensor(
                checkpoint,
                b,
                &format!("{lp}.post_attention_layernorm.weight"),
            )
            .await?;
            let mut proj = Vec::with_capacity(7);
            for (pi, name) in PROJECTIONS.iter().enumerate() {
                let module = format!("{lp}.{name}");
                let (base, [out_features, in_features], values) =
                    read_tensor(checkpoint, b, &format!("{module}.weight")).await?;
                let trained = layer_ok(i) && projections.contains(&pi);
                let start = init.get(module.as_str());
                let effective = base.clone();
                let trainable = if !trained {
                    None
                } else {
                    match options.params.method {
                        TrainMethod::Lora { rank, alpha } => {
                            if rank == 0 {
                                return Err(invalid("LoRA rank must be at least 1"));
                            }
                            let scaling = alpha / rank as f32;
                            let (a, bm) = match start {
                                Some(DeltaMatrix {
                                    values:
                                        DeltaValues::Lora {
                                            a,
                                            b: bv,
                                            rank: r,
                                            scaling: s,
                                        },
                                    out_features: o,
                                    in_features: n,
                                    ..
                                }) if *r == rank && *o == out_features && *n == in_features => {
                                    // Same function at this run's scaling.
                                    let f = s / scaling;
                                    (a.clone(), bv.iter().map(|v| v * f).collect())
                                }
                                Some(_) => {
                                    return Err(invalid(format!(
                                        "the initial delta of `{module}` is not a rank-{rank} LoRA of its shape"
                                    )));
                                }
                                None => {
                                    // PEFT: kaiming_uniform_(a = sqrt(5)) → U(±1/sqrt(in)).
                                    let bound = 1.0 / (in_features as f64).sqrt();
                                    let a = (0..rank * in_features)
                                        .map(|_| ((rng.unit() * 2.0 - 1.0) * bound) as f32)
                                        .collect();
                                    (a, vec![0f32; out_features * rank])
                                }
                            };
                            let a = add_param(a, [rank, in_features])?;
                            let bi = add_param(bm, [out_features, rank])?;
                            Some(Trainable::Lora { a, b: bi, scaling })
                        }
                        TrainMethod::Full => {
                            let d = match start {
                                Some(
                                    m @ DeltaMatrix {
                                        out_features: o,
                                        in_features: n,
                                        ..
                                    },
                                ) if *o == out_features && *n == in_features => m.dense(),
                                Some(_) => {
                                    return Err(invalid(format!(
                                        "the initial delta of `{module}` does not have its shape"
                                    )));
                                }
                                None => vec![0f32; out_features * in_features],
                            };
                            let d = add_param(d, [out_features, in_features])?;
                            Some(Trainable::Dense { d })
                        }
                    }
                };
                proj.push(Proj {
                    base,
                    effective,
                    out_features,
                    in_features,
                    trainable,
                    base_sq_norm: sq_norm(&values),
                    module,
                });
            }
            if i == 0 {
                num_heads = proj[0].out_features / head_dim;
                num_kv_heads = proj[1].out_features / head_dim;
            }
            layers.push(Layer {
                attn_norm,
                mlp_norm,
                proj,
            });
        }
        if num_heads == 0
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || num_heads * head_dim != layers[0].proj[0].out_features
        {
            return Err(ModelError::Weights(format!(
                "attention projections do not split into heads of {head_dim}"
            )));
        }
        let rope_cfg = &text.rope;
        let rope = webslm_ops::Rope {
            head_dim,
            rotary_dim: rope_cfg.rotary_dim(head_dim),
            inv_freq: rope_cfg.inv_freq(head_dim),
            attention_scaling: 1.0,
            position_axes: Vec::new(),
        };
        let rope_t = rope_transpose(&rope);
        let mut trainer = Self {
            backend,
            net: Net {
                embed,
                lm_head,
                final_norm,
                layers,
                eps: text.norm_eps as f32,
                rope,
                rope_t,
                num_heads,
                num_kv_heads,
                head_dim,
                hidden,
                vocab,
            },
            params,
            rng,
            options,
            groups: Vec::new(),
            step: 0,
            prefix: prefix.to_owned(),
        };
        if trainer.net.first_trainable() == trainer.net.layers.len() {
            return Err(invalid("no projection selected for training"));
        }
        if let Some(init) = &trainer.options.init {
            for m in &init.matrices {
                if !trainer.net.layers.iter().any(|l| {
                    l.proj
                        .iter()
                        .any(|p| p.module == m.module && p.trainable.is_some())
                }) {
                    return Err(invalid(format!(
                        "the initial delta changes `{}`, which is not trained",
                        m.module
                    )));
                }
            }
        }
        trainer.refresh_effective()?;
        trainer
            .backend
            .synchronize()
            .await
            .map_err(crate::error::backend)?;
        Ok(trainer)
    }
}

/// The teacher kind of a micro-batch (examples of one kind run together).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TeacherKind {
    None,
    TopK(usize),
    Logits,
    Base,
}

impl TeacherKind {
    fn of(example: &Example, kl: f32) -> Self {
        if kl == 0.0 {
            return Self::None;
        }
        match &example.teacher {
            ExampleTeacher::None => Self::None,
            ExampleTeacher::TopK { k, .. } => Self::TopK(*k),
            ExampleTeacher::Logits(_) => Self::Logits,
            ExampleTeacher::Base => Self::Base,
        }
    }
}

/// The loss of a chunk of rows and the group of each row.
struct ChunkLoss<T> {
    loss: T,
    groups: Vec<usize>,
}

impl<B: TrainBackend> Trainer<B> {
    /// The backend the trainer runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The options of the run.
    pub fn options(&self) -> &TrainOptions {
        &self.options
    }

    /// Steps taken so far.
    pub fn steps_done(&self) -> usize {
        self.step
    }

    /// Vocabulary size (logits per prediction).
    pub fn vocab_size(&self) -> usize {
        self.net.vocab
    }

    /// Number of trained values.
    pub fn trainable_parameters(&self) -> usize {
        self.params.iter().map(|p| p.shape[0] * p.shape[1]).sum()
    }

    /// Names of the trained modules, in model order.
    pub fn trained_modules(&self) -> Vec<String> {
        self.projections()
            .filter(|p| p.trainable.is_some())
            .map(|p| p.module.clone())
            .collect()
    }

    fn projections(&self) -> impl Iterator<Item = &Proj<B>> {
        self.net.layers.iter().flat_map(|l| l.proj.iter())
    }

    /// Sets the data steps draw from (replacing earlier groups).
    pub fn set_groups(&mut self, groups: Vec<Group>) -> Result<()> {
        if groups.is_empty() {
            return Err(invalid("no data to train on"));
        }
        for (gi, g) in groups.iter().enumerate() {
            if g.examples.is_empty() || g.batch_size == 0 {
                return Err(invalid(format!(
                    "group {gi}: needs examples and a batch size of at least 1"
                )));
            }
            if !(g.weight.is_finite() && g.ce.is_finite() && g.kl.is_finite()) {
                return Err(invalid(format!("group {gi}: weights must be finite")));
            }
            if let Sampling::Weighted(w) = &g.sampling
                && (w.len() != g.examples.len()
                    || w.iter().any(|v| !(v.is_finite() && *v >= 0.0))
                    || w.iter().sum::<f32>() <= 0.0)
            {
                return Err(invalid(format!(
                    "group {gi}: one non-negative sampling weight per example, not all zero"
                )));
            }
            for (ei, e) in g.examples.iter().enumerate() {
                self.check_example(e)
                    .map_err(|m| invalid(format!("group {gi}, example {ei}: {m}")))?;
            }
        }
        self.groups = groups;
        Ok(())
    }

    fn check_example(&self, e: &Example) -> std::result::Result<(), String> {
        let n = e.ids.len();
        let vocab = self.net.vocab;
        if n < 2 {
            return Err("needs at least two tokens".to_owned());
        }
        if let Some(&id) = e.ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(format!("token {id} is outside the vocabulary of {vocab}"));
        }
        if let Some(w) = &e.weights
            && (w.len() != n - 1 || w.iter().any(|v| !v.is_finite()))
        {
            return Err(format!("needs {} finite weights, got {}", n - 1, w.len()));
        }
        match &e.teacher {
            ExampleTeacher::TopK { k, ids, probs } => {
                if *k == 0 || ids.len() != (n - 1) * k || probs.len() != ids.len() {
                    return Err(format!(
                        "a top-{k} teacher needs {} ids and probabilities",
                        (n - 1) * k
                    ));
                }
                if ids.iter().any(|&id| id as usize >= vocab) {
                    return Err("a teacher id is outside the vocabulary".to_owned());
                }
            }
            ExampleTeacher::Logits(l) if l.len() != (n - 1) * vocab => {
                return Err(format!(
                    "teacher logits need {} values, got {}",
                    (n - 1) * vocab,
                    l.len()
                ));
            }
            _ => {}
        }
        Ok(())
    }

    /// The factor of each group's terms: its weight over its reduction's
    /// denominator in `batch`.
    fn factors(&self, batch: &[Item]) -> Vec<f64> {
        self.groups
            .iter()
            .enumerate()
            .map(|(gi, g)| {
                let drawn = batch
                    .iter()
                    .filter(|(bg, _)| *bg == gi)
                    .map(|&(_, e)| &g.examples[e]);
                let denominator: f64 = match g.reduction {
                    Reduction::Sequence => drawn.count() as f64,
                    Reduction::Token => drawn
                        .map(|e| {
                            e.weights.as_ref().map_or((e.ids.len() - 1) as f64, |w| {
                                w.iter().map(|&v| f64::from(v)).sum()
                            })
                        })
                        .sum(),
                };
                if denominator > 0.0 {
                    f64::from(g.weight) / denominator
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Draws the batch of the next step: `batch_size` examples per group.
    fn draw(&mut self) -> Vec<Item> {
        let mut items = Vec::new();
        for (gi, g) in self.groups.iter().enumerate() {
            let n = g.examples.len();
            for j in 0..g.batch_size {
                let index = match &g.sampling {
                    Sampling::Sequential => (self.step * g.batch_size + j) % n,
                    Sampling::Random => ((self.rng.unit() * n as f64) as usize).min(n - 1),
                    Sampling::Weighted(w) => {
                        let total: f64 = w.iter().map(|&v| f64::from(v)).sum();
                        let mut target = self.rng.unit() * total;
                        let mut pick = n - 1;
                        for (i, &v) in w.iter().enumerate() {
                            target -= f64::from(v);
                            if target < 0.0 {
                                pick = i;
                                break;
                            }
                        }
                        pick
                    }
                };
                items.push((gi, index));
            }
        }
        items
    }

    /// Runs the next step on a batch drawn from the groups set with
    /// [`Trainer::set_groups`].
    pub async fn step(&mut self) -> Result<StepReport> {
        if self.groups.is_empty() {
            return Err(invalid("no data: call set_groups first"));
        }
        let batch = self.draw();
        self.step_on(&batch).await
    }

    /// Runs the next step on `batch`: `(group, example)` indices into the
    /// groups set with [`Trainer::set_groups`] (a group's reduction counts
    /// the examples of that group in the batch).
    pub async fn step_on(&mut self, batch: &[(usize, usize)]) -> Result<StepReport> {
        if let Some(&(g, e)) = batch
            .iter()
            .find(|&&(g, e)| g >= self.groups.len() || e >= self.groups[g].examples.len())
        {
            return Err(invalid(format!("no example {e} in group {g}")));
        }
        if batch.is_empty() {
            return Err(invalid("empty batch"));
        }
        let factor = self.factors(batch);
        // Micro-batches of one teacher kind.
        let mut sorted: Vec<(TeacherKind, Item)> = batch
            .iter()
            .map(|&(g, e)| {
                let group = &self.groups[g];
                (TeacherKind::of(&group.examples[e], group.kl), (g, e))
            })
            .collect();
        sorted.sort_by_key(|(kind, _)| *kind);
        let longest = batch
            .iter()
            .map(|&(g, e)| self.groups[g].examples[e].ids.len())
            .max()
            .unwrap_or(1);
        let per_micro = self
            .options
            .micro_batch
            .unwrap_or((MICRO_BATCH_ROWS / longest).max(1))
            .max(1);
        let mut grads: Grads<B> = (0..self.params.len()).map(|_| None).collect();
        let mut losses = Vec::new();
        let mut tokens = 0;
        let mut start = 0;
        while start < sorted.len() {
            let kind = sorted[start].0;
            let mut end = start;
            while end < sorted.len() && sorted[end].0 == kind && end - start < per_micro {
                end += 1;
            }
            let items: Vec<Item> = sorted[start..end].iter().map(|(_, i)| *i).collect();
            tokens += self.run_micro(&items, kind, &factor, &mut grads, &mut losses)?;
            start = end;
        }
        self.update(grads, losses, tokens).await
    }

    /// Forward and backward pass of one micro-batch: accumulates the
    /// gradients and collects the losses. Returns the tokens counted.
    fn run_micro(
        &self,
        items: &[Item],
        kind: TeacherKind,
        factor: &[f64],
        grads: &mut Grads<B>,
        losses: &mut Vec<ChunkLoss<B::Tensor>>,
    ) -> Result<usize> {
        let b = &self.backend;
        let net = &self.net;
        let vocab = net.vocab;
        let seq_len = items
            .iter()
            .map(|&(g, e)| self.groups[g].examples[e].ids.len())
            .max()
            .unwrap_or(1);
        let rows = items.len() * seq_len;
        let mut ids = vec![0u32; rows];
        let mut targets = vec![-1f32; rows];
        let mut coefs = vec![0f32; rows * 2];
        let mut row_group = vec![usize::MAX; rows];
        let k = match kind {
            TeacherKind::TopK(k) => k,
            _ => 0,
        };
        let mut top_ids = vec![0f32; rows * k];
        let mut top_probs = vec![0f32; rows * k];
        let mut teacher_logits = if kind == TeacherKind::Logits {
            vec![0f32; rows * vocab]
        } else {
            Vec::new()
        };
        let mut tokens = 0;
        for (s, &(g, e)) in items.iter().enumerate() {
            let group = &self.groups[g];
            let ex = &group.examples[e];
            let base = s * seq_len;
            let n = ex.ids.len();
            ids[base..base + n].copy_from_slice(&ex.ids);
            let kl_on = kind != TeacherKind::None;
            for t in 0..n - 1 {
                let r = base + t;
                let w = ex.weights.as_ref().map_or(1.0, |w| f64::from(w[t])) * factor[g];
                targets[r] = ex.ids[t + 1] as f32;
                coefs[2 * r] = (w * f64::from(group.ce)) as f32;
                coefs[2 * r + 1] = if kl_on {
                    (w * f64::from(group.kl)) as f32
                } else {
                    0.0
                };
                row_group[r] = g;
                if coefs[2 * r] != 0.0 || coefs[2 * r + 1] != 0.0 {
                    tokens += 1;
                }
            }
            match &ex.teacher {
                ExampleTeacher::TopK { ids: ti, probs, .. } if k > 0 => {
                    for (r, (i, p)) in ti.iter().zip(probs).enumerate() {
                        top_ids[base * k + r] = *i as f32;
                        top_probs[base * k + r] = *p;
                    }
                }
                ExampleTeacher::Logits(l) if kind == TeacherKind::Logits => {
                    teacher_logits[base * vocab..base * vocab + l.len()].copy_from_slice(l);
                }
                _ => {}
            }
        }
        let positions: Vec<u32> = (0..rows).map(|r| (r % seq_len) as u32).collect();
        let pass = Pass {
            b,
            net,
            params: &self.params,
            seq_len,
            positions: &positions,
        };
        // Forward.
        let first = net.first_trainable();
        let mut h = b.gather_rows(&net.embed, &ids).map_err(backend)?;
        for l in 0..first {
            h = pass.layer_forward(l, &h, true, false)?.0;
        }
        let h0 = h.clone();
        let keep = !self.options.checkpointing;
        let mut inputs = Vec::new();
        let mut caches = Vec::new();
        for l in first..net.layers.len() {
            let (y, cache) = pass.layer_forward(l, &h, true, keep)?;
            inputs.push(h);
            caches.push(cache);
            h = y;
        }
        let base_h = if kind == TeacherKind::Base {
            let mut hb = h0;
            for l in first..net.layers.len() {
                hb = pass.layer_forward(l, &hb, false, false)?.0;
            }
            Some(hb)
        } else {
            None
        };
        // Losses, a chunk of rows at a time.
        let head = net.lm_head();
        let chunk = (LOGIT_VALUES / vocab.max(1)).clamp(1, rows);
        let mut d_parts = Vec::new();
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.min(rows - r0);
            let hc = b.slice_rows(&h, r0, n).map_err(backend)?;
            let hn = b
                .rms_norm(&hc, &net.final_norm, net.eps, false)
                .map_err(backend)?;
            let logits = b.gemm(&hn, head, false, true).map_err(backend)?;
            let tt = b.tensor(&targets[r0..r0 + n], [n, 1]).map_err(backend)?;
            let ct = b
                .tensor(&coefs[2 * r0..2 * (r0 + n)], [n, 2])
                .map_err(backend)?;
            let (loss, dlogits) = match kind {
                TeacherKind::None => b.token_loss(&logits, &tt, &ct, Teacher::None),
                TeacherKind::TopK(k) => {
                    let it = b
                        .tensor(&top_ids[r0 * k..(r0 + n) * k], [n, k])
                        .map_err(backend)?;
                    let pt = b
                        .tensor(&top_probs[r0 * k..(r0 + n) * k], [n, k])
                        .map_err(backend)?;
                    b.token_loss(
                        &logits,
                        &tt,
                        &ct,
                        Teacher::TopK {
                            ids: &it,
                            probs: &pt,
                        },
                    )
                }
                TeacherKind::Logits => {
                    let tl = b
                        .tensor(&teacher_logits[r0 * vocab..(r0 + n) * vocab], [n, vocab])
                        .map_err(backend)?;
                    b.token_loss(&logits, &tt, &ct, Teacher::Logits(&tl))
                }
                TeacherKind::Base => {
                    let hb = base_h
                        .as_ref()
                        .ok_or_else(|| invalid("missing base activations"))?;
                    let hbc = b.slice_rows(hb, r0, n).map_err(backend)?;
                    let hbn = b
                        .rms_norm(&hbc, &net.final_norm, net.eps, false)
                        .map_err(backend)?;
                    let tl = b.gemm(&hbn, head, false, true).map_err(backend)?;
                    b.token_loss(&logits, &tt, &ct, Teacher::Logits(&tl))
                }
            }
            .map_err(backend)?;
            losses.push(ChunkLoss {
                loss,
                groups: row_group[r0..r0 + n].to_vec(),
            });
            let dhn = b.gemm(&dlogits, head, false, false).map_err(backend)?;
            let dhc = b
                .rms_norm_backward(&hc, &net.final_norm, &dhn, net.eps)
                .map_err(backend)?;
            d_parts.push(dhc);
            r0 += n;
        }
        let mut dy = if d_parts.len() == 1 {
            d_parts.pop().ok_or_else(|| invalid("no rows"))?
        } else {
            b.concat_rows(&d_parts).map_err(backend)?
        };
        drop(d_parts);
        // Backward, one layer at a time from the top.
        for l in (first..net.layers.len()).rev() {
            let i = l - first;
            let cache = match caches[i].take() {
                Some(c) => c,
                None => pass
                    .layer_forward(l, &inputs[i], true, true)?
                    .1
                    .ok_or_else(|| invalid("missing layer activations"))?,
            };
            match pass.layer_backward(l, &cache, &dy, l > first, grads)? {
                Some(dx) => dy = dx,
                None => break,
            }
        }
        Ok(tokens)
    }

    /// The AdamW update, the norm bound and the step's report (one read).
    async fn update(
        &mut self,
        mut grads: Grads<B>,
        losses: Vec<ChunkLoss<B::Tensor>>,
        tokens: usize,
    ) -> Result<StepReport> {
        let b = &self.backend;
        let opt = self.options.optimizer;
        let lr = opt.lr_at(self.step, self.options.steps);
        let s = AdamWStep {
            lr,
            beta1: opt.beta1,
            beta2: opt.beta2,
            eps: opt.eps,
            weight_decay: opt.weight_decay,
            step: u32::try_from(self.step + 1).unwrap_or(u32::MAX),
        };
        for (p, g) in self.params.iter_mut().zip(grads.iter_mut()) {
            let g = match g.take() {
                Some(g) => g,
                None => b
                    .tensor(&vec![0f32; p.shape[0] * p.shape[1]], p.shape)
                    .map_err(backend)?,
            };
            let (value, m, v) = b.adamw(&p.value, &g, &p.m, &p.v, &s).map_err(backend)?;
            p.value = value;
            p.m = m;
            p.v = v;
        }
        // One read: the losses, then the squared norm terms of each matrix.
        let mut parts = Vec::new();
        let mut loss_rows = 0;
        for c in &losses {
            let n = b.shape(&c.loss)[0];
            parts.push(b.reshape(&c.loss, [1, n]).map_err(backend)?);
            loss_rows += n;
        }
        let mut norm_terms = Vec::new();
        for p in self.net.layers.iter().flat_map(|l| l.proj.iter()) {
            let t = match p.trainable {
                None => continue,
                Some(Trainable::Dense { d }) => {
                    b.sum_squares(&self.params[d].value).map_err(backend)?
                }
                Some(Trainable::Lora { a, b: bi, .. }) => {
                    let (av, bv) = (&self.params[a].value, &self.params[bi].value);
                    let g1 = b.gemm(bv, bv, true, false).map_err(backend)?;
                    let g2 = b.gemm(av, av, false, true).map_err(backend)?;
                    let prod = b.mul(&g1, &g2).map_err(backend)?;
                    let n = self.params[a].shape[0];
                    b.reshape(&prod, [1, n * n]).map_err(backend)?
                }
            };
            norm_terms.push(b.shape(&t)[1]);
            parts.push(t);
        }
        let all = b.concat_cols(&parts).map_err(backend)?;
        let values = b.read(&all).await.map_err(backend)?;
        let mut group_losses = vec![0f64; self.groups.len()];
        let mut loss = 0f64;
        let mut at = 0;
        for c in &losses {
            for &g in &c.groups {
                let v = f64::from(values[at]);
                at += 1;
                if g != usize::MAX {
                    group_losses[g] += v;
                    loss += v;
                }
            }
        }
        debug_assert_eq!(at, loss_rows);
        // The norm bound.
        let ratio = self.options.max_norm_ratio;
        let mut clamped = 0;
        let mut norm_ratios = Vec::new();
        let mut terms = norm_terms.into_iter();
        let mut rescale = Vec::new();
        for p in self.net.layers.iter().flat_map(|l| l.proj.iter()) {
            let Some(tr) = p.trainable else { continue };
            let n = terms.next().unwrap_or(0);
            let sum: f64 = values[at..at + n].iter().map(|&v| f64::from(v)).sum();
            at += n;
            let (sq, target) = match tr {
                Trainable::Dense { d } => (sum, d),
                Trainable::Lora { b: bi, scaling, .. } => (f64::from(scaling).powi(2) * sum, bi),
            };
            let norm = sq.max(0.0).sqrt();
            let base = p.base_sq_norm.sqrt();
            let mut after = norm;
            if let Some(ratio) = ratio {
                let limit = f64::from(ratio) * base;
                if norm > limit {
                    rescale.push((target, (limit / norm) as f32));
                    clamped += 1;
                    after = limit;
                }
            }
            norm_ratios.push((
                p.module.clone(),
                if base > 0.0 {
                    (after / base) as f32
                } else {
                    0.0
                },
            ));
        }
        for (target, f) in rescale {
            let p = &mut self.params[target];
            p.value = b.scale(&p.value, f).map_err(backend)?;
        }
        self.refresh_effective()?;
        let report = StepReport {
            step: self.step,
            lr,
            loss: loss as f32,
            group_losses: group_losses
                .iter()
                .zip(&self.groups)
                .map(|(&l, g)| {
                    if g.weight != 0.0 {
                        (l / f64::from(g.weight)) as f32
                    } else {
                        0.0
                    }
                })
                .collect(),
            tokens,
            clamped,
            norm_ratios,
        };
        self.step += 1;
        Ok(report)
    }

    /// Recomputes `W + ΔW` of the dense deltas.
    fn refresh_effective(&mut self) -> Result<()> {
        let b = &self.backend;
        for layer in &mut self.net.layers {
            for p in &mut layer.proj {
                if let Some(Trainable::Dense { d }) = p.trainable {
                    p.effective = b.add(&p.base, &self.params[d].value).map_err(backend)?;
                }
            }
        }
        Ok(())
    }

    /// The trained values, read back from the backend.
    pub async fn delta(&self) -> Result<Delta> {
        let b = &self.backend;
        let mut matrices = Vec::new();
        for p in self.projections() {
            let values = match p.trainable {
                None => continue,
                Some(Trainable::Dense { d }) => {
                    DeltaValues::Dense(b.read(&self.params[d].value).await.map_err(backend)?)
                }
                Some(Trainable::Lora { a, b: bi, scaling }) => DeltaValues::Lora {
                    a: b.read(&self.params[a].value).await.map_err(backend)?,
                    b: b.read(&self.params[bi].value).await.map_err(backend)?,
                    rank: self.params[a].shape[0],
                    scaling,
                },
            };
            matrices.push(DeltaMatrix {
                module: p.module.clone(),
                out_features: p.out_features,
                in_features: p.in_features,
                values,
            });
        }
        let alpha = match self.options.params.method {
            TrainMethod::Lora { alpha, .. } => alpha,
            TrainMethod::Full => 1.0,
        };
        Ok(Delta { matrices, alpha })
    }

    /// The gradients of the trainable parameters on `batch` (as in
    /// [`Trainer::step_on`], without updating anything) and the objective:
    /// for each trained module, the gradient of `A` and `B` (LoRA) or of
    /// `ΔW`, by parameter name (`<module>.lora_A`, `<module>.lora_B`,
    /// `<module>.delta`).
    pub async fn gradients(
        &self,
        batch: &[(usize, usize)],
    ) -> Result<(f32, BTreeMap<String, Vec<f32>>)> {
        let b = &self.backend;
        let factor = self.factors(batch);
        let mut grads: Grads<B> = (0..self.params.len()).map(|_| None).collect();
        let mut losses = Vec::new();
        let mut by_kind: BTreeMap<TeacherKind, Vec<Item>> = BTreeMap::new();
        for &(g, e) in batch {
            let group = &self.groups[g];
            by_kind
                .entry(TeacherKind::of(&group.examples[e], group.kl))
                .or_default()
                .push((g, e));
        }
        for (kind, items) in by_kind {
            self.run_micro(&items, kind, &factor, &mut grads, &mut losses)?;
        }
        let mut loss = 0f64;
        for c in &losses {
            let values = b.read(&c.loss).await.map_err(backend)?;
            loss += values
                .iter()
                .zip(&c.groups)
                .filter(|(_, g)| **g != usize::MAX)
                .map(|(&v, _)| f64::from(v))
                .sum::<f64>();
        }
        let mut out = BTreeMap::new();
        for p in self.projections() {
            let named: Vec<(String, usize)> = match p.trainable {
                None => continue,
                Some(Trainable::Dense { d }) => vec![(format!("{}.delta", p.module), d)],
                Some(Trainable::Lora { a, b: bi, .. }) => vec![
                    (format!("{}.lora_A", p.module), a),
                    (format!("{}.lora_B", p.module), bi),
                ],
            };
            for (name, i) in named {
                let values = match &grads[i] {
                    Some(g) => b.read(g).await.map_err(backend)?,
                    None => vec![0f32; self.params[i].shape[0] * self.params[i].shape[1]],
                };
                out.insert(name, values);
            }
        }
        Ok((loss as f32, out))
    }

    /// The `transformers` module prefix of the model (`model`).
    pub fn module_prefix(&self) -> &str {
        &self.prefix
    }

    /// Hidden size.
    pub fn hidden_size(&self) -> usize {
        self.net.hidden
    }
}

#[cfg(test)]
mod tests;
