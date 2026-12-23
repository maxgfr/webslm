//! Sana's linear-attention diffusion transformer (`SanaTransformer2DModel`,
//! here with Sana-Sprint's guidance embedding).
//!
//! Latent pixels are tokens (patch size 1): a 1x1 convolution embeds them,
//! then each block modulates a LayerNorm with the timestep (AdaLN-single:
//! a shared projection of the time embedding plus a per-block table),
//! mixes the tokens with ReLU linear attention ([`Backend::linear_attention`],
//! linear in the number of pixels), attends to the prompt with softmax
//! cross-attention, and runs a GLU feed-forward with a 3x3 depthwise
//! convolution between its projections (`GLUMBConv`). The prompt is
//! Gemma's hidden states, projected and normalized once per image.

// After huggingface/diffusers (src/diffusers/models/transformers/
// sana_transformer.py, attention_processor.py `SanaLinearAttnProcessor2_0`,
// embeddings.py), licensed under Apache-2.0. See THIRD_PARTY.md.

use serde_json::Value;
use webslm_core::WeightSource;
use webslm_core::diffusion::timestep_embedding;
use webslm_core::size::product;
use webslm_ops::{
    Backend, Conv2dParams, EncoderAttentionParams, Gelu, LinearAttentionParams, Unary,
};

use super::layers::Image;
use super::size_field;
use crate::blocks::{Linear, Loader, RmsNorm};
use crate::error::{ModelError, Result, backend};

/// Width of the sinusoidal embeddings of the time and the guidance.
const TIME_PROJ_DIM: usize = 256;

/// `TimestepEmbedding`: linear, SiLU, linear.
struct TimeMlp<B: Backend> {
    linear_1: Linear<B>,
    linear_2: Linear<B>,
}

impl<B: Backend> TimeMlp<B> {
    async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear_1: Linear::load(loader, &format!("{prefix}.linear_1")).await?,
            linear_2: Linear::load(loader, &format!("{prefix}.linear_2")).await?,
        })
    }

    /// The embedding of a scalar, sinusoidal first (`flip_sin_to_cos`, no
    /// shift, as `Timesteps(256, True, 0)`).
    fn forward(&self, b: &B, value: f32) -> Result<B::Tensor> {
        let x = timestep_embedding(value, TIME_PROJ_DIM, true, 0.0);
        let x = b.tensor(&x, [1, TIME_PROJ_DIM]).map_err(backend)?;
        let h = self.linear_1.forward(b, &x)?;
        let h = b.unary(&h, Unary::Silu).map_err(backend)?;
        self.linear_2.forward(b, &h)
    }
}

/// One `SanaTransformerBlock`.
struct SanaBlock<B: Backend> {
    /// `[6, dim]`: shift, scale and gate of the attention, then of the
    /// feed-forward, added to the time projection.
    scale_shift_table: Vec<f32>,
    /// Self-attention: q, k, v stacked.
    qkv: Linear<B>,
    norm_q: RmsNorm<B>,
    norm_k: RmsNorm<B>,
    out: Linear<B>,
    /// Cross-attention.
    cross_q: Linear<B>,
    cross_kv: Linear<B>,
    cross_norm_q: RmsNorm<B>,
    cross_norm_k: RmsNorm<B>,
    cross_out: Linear<B>,
    /// `GLUMBConv`.
    ff_inverted: Linear<B>,
    ff_depth_weight: B::Tensor,
    ff_depth_bias: Option<B::Tensor>,
    ff_point: Linear<B>,
}

/// The keys and values of the prompt for every block's cross-attention,
/// computed once per image.
pub struct SanaContext<B: Backend> {
    kv: Vec<(B::Tensor, B::Tensor)>,
}

/// The Sana transformer.
pub struct SanaTransformer<B: Backend> {
    patch_embed: Linear<B>,
    timestep_embedder: TimeMlp<B>,
    guidance_embedder: Option<TimeMlp<B>>,
    /// `time_embed.linear`: SiLU(conditioning) to the six modulations of
    /// every block.
    time_linear: Linear<B>,
    caption_1: Linear<B>,
    caption_2: Linear<B>,
    caption_norm: RmsNorm<B>,
    blocks: Vec<SanaBlock<B>>,
    /// `[2, dim]`: shift and scale of the output norm.
    scale_shift_table: Vec<f32>,
    proj_out: Linear<B>,
    dim: usize,
    in_channels: usize,
    heads: usize,
    head_dim: usize,
    cross_heads: usize,
    cross_head_dim: usize,
    /// The guidance input is `guidance · guidance_embeds_scale`.
    guidance_scale: f32,
    norm_eps: f32,
}

async fn table<S: WeightSource, B: Backend>(
    loader: &Loader<'_, S, B>,
    name: &str,
    rows: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let values = loader.checkpoint.read_f32(name).await?;
    if values.len() as u64 != product(&[rows, dim]) {
        return Err(ModelError::Weights(format!(
            "`{name}` has {} values, expected {rows}x{dim}",
            values.len()
        )));
    }
    Ok(values)
}

impl<B: Backend> SanaTransformer<B> {
    /// Loads the transformer; head counts and sizes come from `config`
    /// (`num_attention_heads`, `attention_head_dim`,
    /// `num_cross_attention_heads`, `cross_attention_head_dim`), every
    /// other size from the weights.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        let patch = size_field(config, "patch_size")?.unwrap_or(1);
        if patch != 1 {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "Sana transformer with patches of {patch}"
            )));
        }
        let patch_embed = Linear::load_flattened(loader, "patch_embed.proj").await?;
        let (dim, in_channels) = (patch_embed.out_features(), patch_embed.in_features());
        let heads = size_field(config, "num_attention_heads")?.unwrap_or(0);
        let head_dim = size_field(config, "attention_head_dim")?.unwrap_or(0);
        let cross_heads = size_field(config, "num_cross_attention_heads")?.unwrap_or(0);
        let cross_head_dim = size_field(config, "cross_attention_head_dim")?.unwrap_or(0);
        if dim == 0
            || product(&[heads, head_dim]) != dim as u64
            || product(&[cross_heads, cross_head_dim]) != dim as u64
        {
            return Err(ModelError::Weights(format!(
                "Sana transformer of width {dim}: {heads} heads of {head_dim}, {cross_heads} cross-attention heads of {cross_head_dim}"
            )));
        }
        let guidance_embedder = if loader.has("time_embed.guidance_embedder.linear_1.weight") {
            Some(TimeMlp::load(loader, "time_embed.guidance_embedder").await?)
        } else {
            return Err(ModelError::UnsupportedArchitecture(
                "Sana transformer without a guidance embedding (only Sana-Sprint is supported)"
                    .to_owned(),
            ));
        };
        let eps = 1e-5;
        let mut blocks = Vec::new();
        while loader.has(&format!(
            "transformer_blocks.{}.scale_shift_table",
            blocks.len()
        )) {
            let p = format!("transformer_blocks.{}", blocks.len());
            let n = |name: &str| format!("{p}.{name}");
            let (qkv, _) =
                Linear::load_stacked(loader, &[n("attn1.to_q"), n("attn1.to_k"), n("attn1.to_v")])
                    .await?;
            let (cross_kv, _) =
                Linear::load_stacked(loader, &[n("attn2.to_k"), n("attn2.to_v")]).await?;
            let depth = n("ff.conv_depth.weight");
            let shape = loader.shape(&depth)?;
            let [channels, 1, 3, 3] = shape[..] else {
                return Err(ModelError::Weights(format!(
                    "`{depth}` has shape {shape:?}, expected [channels, 1, 3, 3]"
                )));
            };
            blocks.push(SanaBlock {
                scale_shift_table: table(loader, &n("scale_shift_table"), 6, dim).await?,
                qkv,
                norm_q: RmsNorm::load(loader, &n("attn1.norm_q.weight"), eps).await?,
                norm_k: RmsNorm::load(loader, &n("attn1.norm_k.weight"), eps).await?,
                out: Linear::load(loader, &n("attn1.to_out.0")).await?,
                cross_q: Linear::load(loader, &n("attn2.to_q")).await?,
                cross_kv,
                cross_norm_q: RmsNorm::load(loader, &n("attn2.norm_q.weight"), eps).await?,
                cross_norm_k: RmsNorm::load(loader, &n("attn2.norm_k.weight"), eps).await?,
                cross_out: Linear::load(loader, &n("attn2.to_out.0")).await?,
                ff_inverted: Linear::load_flattened(loader, &n("ff.conv_inverted")).await?,
                ff_depth_weight: loader.tensor(&depth, channels, 9).await?,
                ff_depth_bias: loader.optional_vector(&n("ff.conv_depth.bias")).await?,
                ff_point: Linear::load_flattened(loader, &n("ff.conv_point")).await?,
            });
        }
        if blocks.is_empty() {
            return Err(ModelError::Weights("no Sana transformer block".to_owned()));
        }
        Ok(Self {
            patch_embed,
            timestep_embedder: TimeMlp::load(loader, "time_embed.timestep_embedder").await?,
            guidance_embedder,
            time_linear: Linear::load(loader, "time_embed.linear").await?,
            caption_1: Linear::load(loader, "caption_projection.linear_1").await?,
            caption_2: Linear::load(loader, "caption_projection.linear_2").await?,
            caption_norm: RmsNorm::load(loader, "caption_norm.weight", eps).await?,
            blocks,
            scale_shift_table: table(loader, "scale_shift_table", 2, dim).await?,
            proj_out: Linear::load(loader, "proj_out").await?,
            dim,
            in_channels,
            heads,
            head_dim,
            cross_heads,
            cross_head_dim,
            guidance_scale: config
                .get("guidance_embeds_scale")
                .and_then(Value::as_f64)
                .unwrap_or(0.1) as f32,
            norm_eps: config
                .get("norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-6) as f32,
        })
    }

    /// Latent channels it reads and predicts.
    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    /// Width of the text it reads (Gemma's hidden size).
    pub fn caption_channels(&self) -> usize {
        self.caption_1.in_features()
    }

    /// The cross-attention keys and values of a prompt (`text`: the text
    /// encoder's rows the transformer reads, `[tokens, caption_channels]`).
    pub fn context(&self, b: &B, text: &B::Tensor) -> Result<SanaContext<B>> {
        let h = self.caption_1.forward(b, text)?;
        let h = b.gelu(&h, Gelu::Tanh).map_err(backend)?;
        let h = self.caption_2.forward(b, &h)?;
        let ctx = self.caption_norm.forward(b, &h)?;
        let mut kv = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let both = block.cross_kv.forward(b, &ctx)?;
            let parts = b
                .split_cols(&both, &[self.dim, self.dim])
                .map_err(backend)?;
            let k = block.cross_norm_k.forward(b, &parts[0])?;
            kv.push((k, parts[1].clone()));
        }
        Ok(SanaContext { kv })
    }

    /// The prediction for latents `x` (`[h * w, in_channels]`) at network
    /// time `t` (in `[0, 1]`) and guidance scale `guidance` (embedded as
    /// `guidance · guidance_embeds_scale`).
    pub async fn forward(
        &self,
        b: &B,
        x: &Image<B>,
        t: f32,
        guidance: f32,
        context: &SanaContext<B>,
    ) -> Result<B::Tensor> {
        let d = self.dim;
        // Conditioning, then the six modulations of every block (read back:
        // each block adds its own table on the host).
        let mut cond = self.timestep_embedder.forward(b, t)?;
        if let Some(g) = &self.guidance_embedder {
            let emb = g.forward(b, guidance * self.guidance_scale)?;
            cond = b.add(&cond, &emb).map_err(backend)?;
        }
        let act = b.unary(&cond, Unary::Silu).map_err(backend)?;
        let modulation = self.time_linear.forward(b, &act)?;
        let modulation = b.read(&modulation).await.map_err(backend)?;
        let cond = b.read(&cond).await.map_err(backend)?;
        if modulation.len() != 6 * d || cond.len() != d {
            return Err(ModelError::Weights(format!(
                "time embedding of {} values for a width of {d}",
                modulation.len()
            )));
        }
        let row = |values: Vec<f32>| b.tensor(&values, [1, d]).map_err(backend);
        // `table[k] + modulation[k]`, plus one for scales.
        let modulated = |table: &[f32], k: usize, one: f32| -> Vec<f32> {
            (0..d)
                .map(|i| table[k * d + i] + modulation[k * d + i] + one)
                .collect()
        };

        let mut h = self.patch_embed.forward(b, &x.data)?;
        let (rows, cols) = (x.height, x.width);
        let self_params = LinearAttentionParams {
            num_heads: self.heads,
            head_dim: self.head_dim,
            eps: 1e-15,
        };
        let cross_params = EncoderAttentionParams {
            num_heads: self.cross_heads,
            head_dim: self.cross_head_dim,
            scale: 1.0 / (self.cross_head_dim as f32).sqrt(),
            window: None,
        };
        for (block, (k_ctx, v_ctx)) in self.blocks.iter().zip(&context.kv) {
            let table = &block.scale_shift_table;
            // Self-attention on the modulated norm.
            let weight = row(modulated(table, 1, 1.0))?;
            let bias = row(modulated(table, 0, 0.0))?;
            let gate = row(modulated(table, 2, 0.0))?;
            let n = b
                .layer_norm(&h, &weight, Some(&bias), self.norm_eps)
                .map_err(backend)?;
            let qkv = block.qkv.forward(b, &n)?;
            let parts = b.split_cols(&qkv, &[d, d, d]).map_err(backend)?;
            let q = block.norm_q.forward(b, &parts[0])?;
            let k = block.norm_k.forward(b, &parts[1])?;
            let q = b.unary(&q, Unary::Relu).map_err(backend)?;
            let k = b.unary(&k, Unary::Relu).map_err(backend)?;
            let attn = b
                .linear_attention(&q, &k, &parts[2], &self_params)
                .map_err(backend)?;
            let attn = block.out.forward(b, &attn)?;
            let attn = b.mul(&attn, &gate).map_err(backend)?;
            h = b.add(&h, &attn).map_err(backend)?;

            // Cross-attention from the unnormalized tokens.
            let q = block.cross_q.forward(b, &h)?;
            let q = block.cross_norm_q.forward(b, &q)?;
            let attn = b
                .encoder_attention(&q, k_ctx, v_ctx, &cross_params)
                .map_err(backend)?;
            h = block.cross_out.forward_residual(b, &attn, &h, None)?;

            // Feed-forward on the modulated norm.
            let weight = row(modulated(table, 4, 1.0))?;
            let bias = row(modulated(table, 3, 0.0))?;
            let gate = row(modulated(table, 5, 0.0))?;
            let n = b
                .layer_norm(&h, &weight, Some(&bias), self.norm_eps)
                .map_err(backend)?;
            let f = block.ff_inverted.forward(b, &n)?;
            let f = b.unary(&f, Unary::Silu).map_err(backend)?;
            let channels = block.ff_inverted.out_features();
            let f = b
                .depthwise_conv2d(
                    &f,
                    &block.ff_depth_weight,
                    block.ff_depth_bias.as_ref(),
                    &Conv2dParams::same(rows, cols, channels, 3),
                )
                .map_err(backend)?;
            let half = channels / 2;
            let parts = b.split_cols(&f, &[half, half]).map_err(backend)?;
            let gated = b.unary(&parts[1], Unary::Silu).map_err(backend)?;
            let f = b.mul(&parts[0], &gated).map_err(backend)?;
            let f = block.ff_point.forward(b, &f)?;
            let f = b.mul(&f, &gate).map_err(backend)?;
            h = b.add(&h, &f).map_err(backend)?;
        }
        // Output norm: shift and scale from the table plus the
        // conditioning.
        let shift: Vec<f32> = (0..d)
            .map(|i| self.scale_shift_table[i] + cond[i])
            .collect();
        let scale: Vec<f32> = (0..d)
            .map(|i| self.scale_shift_table[d + i] + cond[i] + 1.0)
            .collect();
        let n = b
            .layer_norm(&h, &row(scale)?, Some(&row(shift)?), 1e-6)
            .map_err(backend)?;
        self.proj_out.forward(b, &n)
    }
}
