//! A skycmd model on webslm's public API, without forking webslm:
//! [maxgfr/skycmd](https://github.com/maxgfr/skycmd)'s `s6-ear2-nano`, an
//! end-of-turn detector, loaded from its own GGUF file
//! (`general.architecture = "skycmd-turn"`).
//!
//! The model reads the last 4 s of audio as 400 hops of 43 features (40
//! log10 mel values, f0, voicing, energy), groups them 8 by 8 into 50
//! positions and answers the probability that the speaker has finished:
//!
//! 1. a projection of each position (`patch_proj`, with bias);
//! 2. four pre-norm encoder blocks: a LayerNorm without bias, a fused QKV
//!    projection, rotate-half RoPE on the queries and keys, full
//!    bidirectional attention, the output projection, then a LayerNorm and
//!    a GELU feed-forward. The four matrices of a block are ternary: each
//!    weight is `t · γ_row` with `t ∈ {−1, 0, +1}`, stored 2 bits per
//!    weight (`{name}.tq`, an `I8` tensor) next to one scale per row
//!    (`{name}.scale`);
//! 3. a final LayerNorm, attention pooling over the positions
//!    (`Linear(d, 64)`, `tanh`, `Linear(64, 1)`, softmax) and a head
//!    (`Linear(d, 64)`, GELU, `Linear(64, 1)`): the logit, and
//!    `σ(logit / temperature)`.
//!
//! What webslm provides: the GGUF reader ([`GgufSource`], its tensor
//! directory and metadata), the [`Loader`], the public blocks ([`Linear`],
//! [`LayerNorm`]) and the backend ops (`matmul`, `matmul_add`, `rope`,
//! `encoder_attention`, `gelu`), so the encoder runs on the CPU (native or
//! wasm32) or WebGPU. What this crate adds: reading the configuration from
//! the file's `skycmd-turn.*` keys, decoding the ternary matrices (webslm
//! has no 2-bit ternary format, so they are expanded to f32 at load time,
//! which is also how sky-infer computes them by default), the window
//! normalization of skycmd's front end, and the pooling and head, a few
//! thousand operations computed on the host from the hidden states.
//!
//! `tests/turn.rs` checks the decisions against sky-infer itself.

use webslm_core::checkpoint::Checkpoint;
use webslm_core::gguf::{GgufFile, GgufSource};
use webslm_core::{HostWeight, WeightFormat, WeightSource};
use webslm_models::ModelError;
use webslm_models::blocks::{LayerNorm, Linear, Loader};
use webslm_models::error::backend;
use webslm_ops::{Backend, EncoderAttentionParams, Gelu, Rope};

pub use webslm_models::Result;

/// `general.architecture` of the files this crate reads.
pub const ARCHITECTURE: &str = "skycmd-turn";
/// Features of one hop: 40 log10 mel values, f0, voicing, energy.
pub const CHANNELS: usize = 43;
/// Mel values at the start of each hop.
pub const MELS: usize = 40;
/// Index of the energy feature in a hop.
pub const ENERGY: usize = 42;

fn config_error(key: &str) -> ModelError {
    ModelError::Weights(format!(
        "the {ARCHITECTURE} file has no `{ARCHITECTURE}.{key}`"
    ))
}

/// The hyperparameters, from the file's `skycmd-turn.*` keys.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnConfig {
    /// Width of the encoder (`embedding_length`).
    pub hidden_size: usize,
    /// Width of the feed-forward (`feed_forward_length`).
    pub intermediate_size: usize,
    /// Attention heads (`head_count`).
    pub num_heads: usize,
    /// Encoder blocks (`block_count`).
    pub blocks: usize,
    /// Hops a decision reads (`window_hops`).
    pub window_hops: usize,
    /// Hops grouped into one position (`hops_per_position`).
    pub hops_per_position: usize,
    /// Features per hop (`channel_count`).
    pub channels: usize,
    /// Width of the pooling's hidden layer (`pool_length`).
    pub pool_hidden: usize,
    /// Width of the head's hidden layer (`head_length`).
    pub head_hidden: usize,
    /// RoPE base (`rope_freq_base`).
    pub rope_theta: f32,
    /// LayerNorm epsilon (`layer_norm_epsilon`).
    pub norm_eps: f32,
    /// The probability is `σ(logit / temperature)` (`temperature`).
    pub temperature: f32,
    /// Threshold of the median operating point (`threshold_p50`).
    pub threshold_p50: f32,
    /// Threshold at 85% precision on the validation set (`threshold_p85`).
    pub threshold_p85: f32,
}

impl TurnConfig {
    /// Reads the configuration of a `skycmd-turn` file.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        match gguf.architecture() {
            Some(ARCHITECTURE) => {}
            other => {
                return Err(ModelError::UnsupportedArchitecture(format!(
                    "{other:?} (expected {ARCHITECTURE})"
                )));
            }
        }
        let int = |key: &str| {
            gguf.arch_value(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| config_error(key))
        };
        let float = |key: &str| {
            gguf.arch_value(key)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or_else(|| config_error(key))
        };
        let config = Self {
            hidden_size: int("embedding_length")?,
            intermediate_size: int("feed_forward_length")?,
            num_heads: int("head_count")?,
            blocks: int("block_count")?,
            window_hops: int("window_hops")?,
            hops_per_position: int("hops_per_position")?,
            channels: int("channel_count")?,
            pool_hidden: int("pool_length")?,
            head_hidden: int("head_length")?,
            rope_theta: float("rope_freq_base")?,
            norm_eps: float("layer_norm_epsilon")?,
            temperature: float("temperature")?,
            threshold_p50: float("threshold_p50").unwrap_or(0.5),
            threshold_p85: float("threshold_p85")?,
        };
        let head_dim = config.hidden_size / config.num_heads.max(1);
        if config.num_heads == 0
            || !config.hidden_size.is_multiple_of(config.num_heads)
            || !head_dim.is_multiple_of(2)
            || config.hops_per_position == 0
            || config.channels != CHANNELS
        {
            return Err(ModelError::Weights(format!(
                "unsupported {ARCHITECTURE} shape: {config:?}"
            )));
        }
        Ok(config)
    }

    /// Size of one attention head.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Values of one position: `hops_per_position` hops of `channels`.
    pub fn input_width(&self) -> usize {
        self.hops_per_position * self.channels
    }

    /// Positions of a full window.
    pub fn max_positions(&self) -> usize {
        self.window_hops / self.hops_per_position
    }
}

/// Bytes of one packed ternary row of `cols` weights (4 per byte).
fn row_bytes(cols: usize) -> usize {
    cols.div_ceil(4)
}

/// Decodes a packed ternary matrix: weight `j` of row `r` is in bits
/// `2 · (j % 4)` of byte `j / 4` of the row (`00` = 0, `01` = +1,
/// `10` = −1), times `scale[r]`.
pub fn decode_ternary(packed: &[u8], scale: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let stride = row_bytes(cols);
    if packed.len() != rows * stride || scale.len() != rows {
        return Err(ModelError::Weights(format!(
            "a ternary {rows}x{cols} matrix in {} bytes with {} scales",
            packed.len(),
            scale.len()
        )));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for (row, &gamma) in packed.chunks_exact(stride).zip(scale) {
        for j in 0..cols {
            let t: f32 = match (row[j / 4] >> (2 * (j % 4))) & 3 {
                0b00 => 0.0,
                0b01 => 1.0,
                0b10 => -1.0,
                _ => return Err(ModelError::Weights("ternary code 11".to_owned())),
            };
            out.push(t * gamma);
        }
    }
    Ok(out)
}

/// A ternary matrix `{base}.tq` / `{base}.scale` of `rows x cols`, expanded
/// to `format` (f32 keeps sky-infer's arithmetic) and uploaded.
async fn ternary<S: WeightSource, B: Backend>(
    loader: &Loader<'_, S, B>,
    base: &str,
    rows: usize,
    cols: usize,
) -> Result<B::Weight> {
    let packed = loader.checkpoint.read_bytes(&format!("{base}.tq")).await?;
    let scale = loader.checkpoint.read_f32(&format!("{base}.scale")).await?;
    let values = decode_ternary(&packed, &scale, rows, cols)?;
    let weight = HostWeight::from_f32(rows, cols, &values, loader.stored_format())?;
    loader.backend.upload_weight(weight).map_err(backend)
}

/// A small float layer computed on the host (pooling and head).
#[derive(Debug, Clone)]
struct HostLinear {
    /// `[out, in]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_features: usize,
}

impl HostLinear {
    async fn load<S: WeightSource>(checkpoint: &Checkpoint<S>, base: &str) -> Result<Self> {
        let weight = checkpoint.read_f32(&format!("{base}.weight")).await?;
        let bias = checkpoint.read_f32(&format!("{base}.bias")).await?;
        if bias.is_empty() || !weight.len().is_multiple_of(bias.len()) {
            return Err(ModelError::Weights(format!(
                "`{base}`: {} weights for {} outputs",
                weight.len(),
                bias.len()
            )));
        }
        Ok(Self {
            in_features: weight.len() / bias.len(),
            weight,
            bias,
        })
    }

    /// `W x + b` of one row.
    fn forward(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend(
            self.weight
                .chunks_exact(self.in_features)
                .zip(&self.bias)
                .map(|(w, &b)| w.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b),
        );
    }
}

struct Block<B: Backend> {
    attn_norm: LayerNorm<B>,
    /// `[3d, d]`: queries, keys and values.
    qkv: B::Weight,
    out: B::Weight,
    ffn_norm: LayerNorm<B>,
    up: B::Weight,
    down: B::Weight,
}

/// One decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnOutput {
    /// The raw logit (before the temperature).
    pub logit: f32,
    /// `σ(logit / temperature)`: the probability that the turn is finished.
    pub prob: f32,
    /// Positions of the window the decision read.
    pub positions: usize,
}

/// A loaded `skycmd-turn` model.
pub struct TurnModel<B: Backend> {
    /// The hyperparameters.
    pub config: TurnConfig,
    backend: B,
    patch_proj: Linear<B>,
    blocks: Vec<Block<B>>,
    out_norm: LayerNorm<B>,
    pool_hidden: Linear<B>,
    pool_score: HostLinear,
    cls_hidden: HostLinear,
    cls_output: HostLinear,
    rope: Rope,
    /// `0, 1, ..., max_positions - 1`.
    positions: Vec<u32>,
}

/// `σ(x)`, without overflow.
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `x · Φ(x)`, the exact GELU, as the CPU backend's `Gelu::Erf`.
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

impl<B: Backend> TurnModel<B> {
    /// Loads the `skycmd-turn` GGUF file `file` from `source` onto
    /// `backend`, its matrices in `format` (`F32` computes what sky-infer
    /// computes; other formats quantize the expanded ternary matrices).
    pub async fn load<S: WeightSource>(
        source: S,
        file: &str,
        backend: B,
        format: WeightFormat,
    ) -> Result<Self> {
        let gguf = GgufSource::open(source, file).await?;
        let config = TurnConfig::from_gguf(gguf.gguf())?;
        let checkpoint = Checkpoint::open(&gguf).await?;
        let loader = Loader::new(&checkpoint, &backend, format);
        let (d, ff) = (config.hidden_size, config.intermediate_size);
        let eps = f64::from(config.norm_eps);
        let mut blocks = Vec::with_capacity(config.blocks);
        for i in 0..config.blocks {
            let p = |s: &str| format!("blk.{i}.{s}");
            blocks.push(Block {
                attn_norm: LayerNorm::load(&loader, &p("attn_norm"), eps).await?,
                qkv: ternary(&loader, &p("attn_qkv"), 3 * d, d).await?,
                out: ternary(&loader, &p("attn_output"), d, d).await?,
                ffn_norm: LayerNorm::load(&loader, &p("ffn_norm"), eps).await?,
                up: ternary(&loader, &p("ffn_up"), ff, d).await?,
                down: ternary(&loader, &p("ffn_down"), d, ff).await?,
            });
        }
        // The small float layers stay in f32 whatever `format` says.
        let f32_loader = loader.with_format(WeightFormat::F32);
        let patch_proj = Linear::load(&f32_loader, "patch_proj").await?;
        let pool_hidden = Linear::load(&f32_loader, "attn_pool.hidden").await?;
        if patch_proj.in_features() != config.input_width()
            || patch_proj.out_features() != d
            || pool_hidden.out_features() != config.pool_hidden
        {
            return Err(ModelError::Weights(format!(
                "patch_proj {}x{} and attn_pool.hidden {} for {config:?}",
                patch_proj.out_features(),
                patch_proj.in_features(),
                pool_hidden.out_features()
            )));
        }
        let head_dim = config.head_dim();
        // sky-infer's frequencies: `1 / θ^(2i/d)` in f32.
        let inv_freq = (0..head_dim / 2)
            .map(|i| 1.0 / config.rope_theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        Ok(Self {
            out_norm: LayerNorm::load(&loader, "out_norm", eps).await?,
            pool_score: HostLinear::load(&checkpoint, "attn_pool.score").await?,
            cls_hidden: HostLinear::load(&checkpoint, "cls.hidden").await?,
            cls_output: HostLinear::load(&checkpoint, "cls.output").await?,
            patch_proj,
            pool_hidden,
            blocks,
            rope: Rope::new(head_dim, inv_freq),
            positions: (0..config.max_positions() as u32).collect(),
            config,
            backend,
        })
    }

    /// The backend the model runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The final normalized hidden states `[t, d]` of a prepared window
    /// (`x`: `[t, input_width]`, [`normalize_window`]'s output), on the
    /// backend.
    pub fn hidden_states(&self, x: &[f32], t: usize) -> Result<B::Tensor> {
        let c = &self.config;
        if t == 0 {
            return Err(ModelError::State(
                "the window is shorter than one position".to_owned(),
            ));
        }
        if t > c.max_positions() || x.len() != t * c.input_width() {
            return Err(ModelError::State(format!(
                "a window of {} values for {t} positions (at most {} positions of {})",
                x.len(),
                c.max_positions(),
                c.input_width()
            )));
        }
        let b = &self.backend;
        let d = c.hidden_size;
        let head_dim = c.head_dim();
        let attention = EncoderAttentionParams {
            num_heads: c.num_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window: None,
        };
        let positions = &self.positions[..t];
        let x = b.tensor(x, [t, c.input_width()]).map_err(backend)?;
        let mut h = self.patch_proj.forward(b, &x)?;
        for block in &self.blocks {
            let normed = block.attn_norm.forward(b, &h)?;
            let qkv = b.matmul(&normed, &block.qkv).map_err(backend)?;
            // The queries and keys rotated together: one RoPE call, whose
            // sines and cosines serve both.
            let parts = b.split_cols(&qkv, &[2 * d, d]).map_err(backend)?;
            let qk = b.rope(&parts[0], positions, &self.rope).map_err(backend)?;
            let qk = b.split_cols(&qk, &[d, d]).map_err(backend)?;
            let attn = b
                .encoder_attention(&qk[0], &qk[1], &parts[1], &attention)
                .map_err(backend)?;
            h = b.matmul_add(&attn, &block.out, &h).map_err(backend)?;
            let normed = block.ffn_norm.forward(b, &h)?;
            let up = b.matmul(&normed, &block.up).map_err(backend)?;
            let up = b.gelu(&up, Gelu::Erf).map_err(backend)?;
            h = b.matmul_add(&up, &block.down, &h).map_err(backend)?;
        }
        self.out_norm.forward(b, &h)
    }

    /// The pooled vector `[d]` of a prepared window: attention pooling of
    /// the final hidden states.
    pub async fn encode(&self, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let b = &self.backend;
        let hidden = self.hidden_states(x, t)?;
        let scores_in = self.pool_hidden.forward(b, &hidden)?;
        let hidden = b.read(&hidden).await.map_err(backend)?;
        let mut scores_in = b.read(&scores_in).await.map_err(backend)?;
        scores_in.iter_mut().for_each(|v| *v = v.tanh());
        let mut scores = Vec::with_capacity(t);
        let mut one = Vec::with_capacity(1);
        for row in scores_in.chunks_exact(self.config.pool_hidden) {
            self.pool_score.forward(row, &mut one);
            scores.push(one[0]);
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for s in &mut scores {
            *s = (*s - max).exp();
            total += *s;
        }
        let d = self.config.hidden_size;
        let mut pooled = vec![0f32; d];
        for (row, &s) in hidden.chunks_exact(d).zip(&scores) {
            let weight = s / total;
            for (p, &v) in pooled.iter_mut().zip(row) {
                *p += weight * v;
            }
        }
        Ok(pooled)
    }

    /// One decision on a prepared window.
    pub async fn forward(&self, x: &[f32], t: usize) -> Result<TurnOutput> {
        let pooled = self.encode(x, t).await?;
        let mut hidden = Vec::with_capacity(self.config.head_hidden);
        self.cls_hidden.forward(&pooled, &mut hidden);
        hidden.iter_mut().for_each(|v| *v = gelu(*v));
        let mut logit = Vec::with_capacity(1);
        self.cls_output.forward(&hidden, &mut logit);
        let logit = logit[0];
        Ok(TurnOutput {
            logit,
            prob: sigmoid(logit / self.config.temperature),
            positions: t,
        })
    }

    /// One decision on raw hops `[n, 43]` (the last `window_hops` are read).
    pub async fn decide_hops(&self, hops: &[f32], n: usize) -> Result<TurnOutput> {
        let c = &self.config;
        if hops.len() != n * c.channels {
            return Err(ModelError::State(format!(
                "{} values for {n} hops of {}",
                hops.len(),
                c.channels
            )));
        }
        let keep = n.min(c.window_hops);
        let tail = &hops[(n - keep) * c.channels..];
        let (x, t) = normalize_window(tail, keep, c.hops_per_position);
        self.forward(&x, t).await
    }

    /// Whether `out` says "finished" at threshold `tau` (e.g.
    /// [`TurnConfig::threshold_p85`]).
    pub fn is_end(&self, out: &TurnOutput, tau: f32) -> bool {
        out.prob >= tau
    }
}

/// The model's input from the last `n` raw hops: the most recent whole
/// positions (`n / per_position` of them, older hops dropped), normalized
/// by [`normalize_hops`]. Returns the values and the number of positions.
pub fn normalize_window(hops: &[f32], n: usize, per_position: usize) -> (Vec<f32>, usize) {
    let positions = n / per_position;
    let keep = positions * per_position;
    let mut out = hops[(n - keep) * CHANNELS..n * CHANNELS].to_vec();
    normalize_hops(&mut out);
    (out, positions)
}

/// Whisper's rule over raw hops `[n, 43]` in place: with `M` their largest
/// log10 mel value, each mel value `x ← (max(x, M − 8) − M + 4) / 4`, the
/// energy shifted the same way `(x − M + 4) / 4`, f0 and voicing unchanged.
pub fn normalize_hops(rows: &mut [f32]) {
    let max = rows
        .as_chunks::<CHANNELS>()
        .0
        .iter()
        .flat_map(|r| r[..MELS].iter().copied())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return;
    }
    let low = max - 8.0;
    for row in rows.as_chunks_mut::<CHANNELS>().0 {
        for v in &mut row[..MELS] {
            *v = (v.max(low) - max + 4.0) / 4.0;
        }
        row[ENERGY] = (row[ENERGY] - max + 4.0) / 4.0;
    }
}
