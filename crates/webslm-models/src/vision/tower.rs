//! The vision transformer shared by the families: pre-norm encoder layers
//! of LayerNorm, bidirectional multi-head attention (optionally rotated by
//! a 2-D RoPE, Qwen) and a GELU MLP, then an optional final LayerNorm
//! (SigLIP's `post_layernorm`).
//!
//! The patch embedding and the position embeddings differ from family to
//! family and are added before [`VisionTower::forward`].

// Adapted from huggingface/candle (candle-transformers/src/models/siglip.rs
// and qwen2_5_vl), licensed under MIT OR Apache-2.0. See THIRD_PARTY.md.

use webslm_core::WeightSource;
use webslm_ops::{Backend, EncoderAttentionParams, Gelu, Rope};

use crate::blocks::{LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// Tensor names of one encoder layer, relative to the layer prefix.
pub(crate) struct LayerNames {
    pub norm1: &'static str,
    pub norm2: &'static str,
    /// Query, key and value projections, or a single fused one.
    pub qkv: &'static [&'static str],
    pub out: &'static str,
    pub fc1: &'static str,
    pub fc2: &'static str,
}

/// SigLIP / SigLIP2 / Idefics3 names.
pub(crate) const SIGLIP_NAMES: LayerNames = LayerNames {
    norm1: "layer_norm1",
    norm2: "layer_norm2",
    qkv: &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    out: "self_attn.out_proj",
    fc1: "mlp.fc1",
    fc2: "mlp.fc2",
};

/// Qwen3-VL / Qwen3.5 names.
pub(crate) const QWEN_NAMES: LayerNames = LayerNames {
    norm1: "norm1",
    norm2: "norm2",
    qkv: &["attn.qkv"],
    out: "attn.proj",
    fc1: "mlp.linear_fc1",
    fc2: "mlp.linear_fc2",
};

/// Settings of a [`VisionTower`] that do not come from the weights.
pub(crate) struct TowerConfig<'a> {
    /// Prefix of layer `i` is `{layers}.{i}`.
    pub layers: &'a str,
    pub num_layers: usize,
    pub names: &'a LayerNames,
    pub heads: usize,
    pub eps: f64,
    pub gelu: Gelu,
    /// The final LayerNorm, used when the checkpoint has it.
    pub post_norm: Option<&'a str>,
}

struct EncoderLayer<B: Backend> {
    norm1: LayerNorm<B>,
    qkv: Linear<B>,
    out: Linear<B>,
    norm2: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

/// A stack of encoder layers.
pub(crate) struct VisionTower<B: Backend> {
    layers: Vec<EncoderLayer<B>>,
    post_norm: Option<LayerNorm<B>>,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    gelu: Gelu,
}

impl<B: Backend> VisionTower<B> {
    /// Loads the layers and the optional final norm.
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        config: &TowerConfig<'_>,
    ) -> Result<Self> {
        let names = config.names;
        let mut loaded = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("{}.{i}", config.layers);
            let qkv_names: Vec<String> = names.qkv.iter().map(|n| format!("{p}.{n}")).collect();
            let qkv = if qkv_names.len() == 1 {
                Linear::load(loader, &qkv_names[0]).await?
            } else {
                Linear::load_stacked(loader, &qkv_names).await?.0
            };
            let norm = |name: &str| format!("{p}.{name}");
            loaded.push(EncoderLayer {
                norm1: LayerNorm::load(loader, &norm(names.norm1), config.eps).await?,
                qkv,
                out: Linear::load(loader, &norm(names.out)).await?,
                norm2: LayerNorm::load(loader, &norm(names.norm2), config.eps).await?,
                fc1: Linear::load(loader, &norm(names.fc1)).await?,
                fc2: Linear::load(loader, &norm(names.fc2)).await?,
            });
        }
        let Some(first) = loaded.first() else {
            return Err(ModelError::Weights(format!(
                "{}: no encoder layer",
                config.layers
            )));
        };
        let hidden = first.out.out_features();
        let heads = config.heads;
        if heads == 0
            || hidden == 0
            || !hidden.is_multiple_of(heads)
            || first.qkv.out_features() != 3 * hidden
        {
            return Err(ModelError::Weights(format!(
                "{}: {heads} heads for a width of {hidden} (qkv yields {})",
                config.layers,
                first.qkv.out_features()
            )));
        }
        let post_norm = match config.post_norm {
            Some(name) if loader.has(&format!("{name}.weight")) => {
                Some(LayerNorm::load(loader, name, config.eps).await?)
            }
            _ => None,
        };
        Ok(Self {
            layers: loaded,
            post_norm,
            hidden,
            heads,
            head_dim: hidden / heads,
            gelu: config.gelu,
        })
    }

    /// Width of the encoder.
    pub(crate) fn hidden(&self) -> usize {
        self.hidden
    }

    /// Size of one attention head.
    pub(crate) fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Every linear layer.
    pub(crate) fn linears(&self) -> Vec<&Linear<B>> {
        self.layers
            .iter()
            .flat_map(|l| [&l.qkv, &l.out, &l.fc1, &l.fc2])
            .collect()
    }

    /// Runs the layers over `x` (`[rows, hidden]`, patch and position
    /// embeddings already added). Attention stays within each segment of
    /// `segments` consecutive rows (one image or frame each; their sum is
    /// `rows`). `rope`, when given, rotates queries and keys at `positions`
    /// (three axes, axis-major, see [`Rope`]).
    pub(crate) fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        segments: &[usize],
        rope: Option<(&Rope, &[u32])>,
    ) -> Result<B::Tensor> {
        let rows = b.shape(x)[0];
        if segments.iter().sum::<usize>() != rows {
            return Err(ModelError::State(format!(
                "vision segments {segments:?} do not cover {rows} rows"
            )));
        }
        let params = EncoderAttentionParams {
            num_heads: self.heads,
            head_dim: self.head_dim,
            scale: 1.0 / (self.head_dim as f32).sqrt(),
            window: None,
        };
        let mut h = x.clone();
        for layer in &self.layers {
            let normed = layer.norm1.forward(b, &h)?;
            let qkv = layer.qkv.forward(b, &normed)?;
            let parts = b.split_cols(&qkv, &[self.hidden; 3]).map_err(backend)?;
            let (mut q, mut k, v) = (parts[0].clone(), parts[1].clone(), parts[2].clone());
            if let Some((rope, positions)) = rope {
                q = b.rope(&q, positions, rope).map_err(backend)?;
                k = b.rope(&k, positions, rope).map_err(backend)?;
            }
            let attn = if segments.len() <= 1 {
                b.encoder_attention(&q, &k, &v, &params).map_err(backend)?
            } else {
                let mut outs = Vec::with_capacity(segments.len());
                let mut at = 0;
                for &len in segments {
                    let slice = |t: &B::Tensor| b.slice_rows(t, at, len).map_err(backend);
                    outs.push(
                        b.encoder_attention(&slice(&q)?, &slice(&k)?, &slice(&v)?, &params)
                            .map_err(backend)?,
                    );
                    at += len;
                }
                b.concat_rows(&outs).map_err(backend)?
            };
            h = layer.out.forward_residual(b, &attn, &h, None)?;
            let normed = layer.norm2.forward(b, &h)?;
            let up = layer.fc1.forward(b, &normed)?;
            let act = b.gelu(&up, self.gelu).map_err(backend)?;
            h = layer.fc2.forward_residual(b, &act, &h, None)?;
        }
        match &self.post_norm {
            Some(norm) => norm.forward(b, &h),
            None => Ok(h),
        }
    }
}
