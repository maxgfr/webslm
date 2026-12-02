//! `UNet2DConditionModel`, the denoising network of Stable Diffusion 1.x /
//! 2.x and their distilled descendants (SD-Turbo, SDXS): a timestep
//! embedding, down blocks of ResNet blocks and spatial transformers with
//! strided convolutions between resolutions, an optional middle block, and
//! up blocks that concatenate the skip connections of the down path.
//!
//! The block structure comes from the weights (which blocks, resnets,
//! attentions, samplers exist); the attention head counts, the norm groups
//! and the timestep embedding settings come from `unet/config.json`.

// After huggingface/diffusers (src/diffusers/models/unets/
// unet_2d_condition.py, unet_2d_blocks.py, embeddings.py), Apache-2.0, and
// huggingface/candle (candle-transformers/src/models/stable_diffusion/
// unet_2d.rs), MIT OR Apache-2.0. See THIRD_PARTY.md.

use serde_json::Value;
use webslm_core::WeightSource;
use webslm_core::diffusion::{guidance_embedding, timestep_embedding};
use webslm_ops::{Backend, Unary};

use super::layers::{Conv2d, GroupNorm, Image, ResnetBlock, SpatialTransformer};
use crate::blocks::{Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// Settings read from `unet/config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct UNetConfig {
    /// Attention heads per down block (`num_attention_heads`, or the
    /// legacy `attention_head_dim`, an int for every block or a list).
    pub heads: Vec<usize>,
    pub groups: usize,
    pub eps: f64,
    pub flip_sin_to_cos: bool,
    pub freq_shift: f32,
    /// Self-attention reads the text too (per down block).
    pub only_cross_attention: Vec<bool>,
    /// Width of the LCM guidance embedding (`time_cond_proj_dim`).
    pub time_cond_proj_dim: Option<usize>,
}

impl UNetConfig {
    /// Reads the settings, refusing conditioning this UNet does not
    /// implement (class embeddings, SDXL's added time embeddings).
    pub fn from_json(config: &Value) -> Result<Self> {
        for unsupported in [
            "class_embed_type",
            "addition_embed_type",
            "encoder_hid_dim_type",
        ] {
            if config.get(unsupported).is_some_and(|v| !v.is_null()) {
                return Err(ModelError::UnsupportedArchitecture(format!(
                    "UNet with `{unsupported}` (SDXL-style conditioning)"
                )));
            }
        }
        let blocks = config
            .get("down_block_types")
            .and_then(Value::as_array)
            .map_or(4, Vec::len);
        let per_block = |key: &str| -> Option<Vec<usize>> {
            match config.get(key)? {
                Value::Number(n) => Some(vec![n.as_u64()? as usize; blocks]),
                Value::Array(a) => a.iter().map(|v| v.as_u64().map(|v| v as usize)).collect(),
                _ => None,
            }
        };
        // diffusers: `num_attention_heads = num_attention_heads or
        // attention_head_dim` (the legacy name holds head counts).
        let heads = per_block("num_attention_heads")
            .or_else(|| per_block("attention_head_dim"))
            .unwrap_or_else(|| vec![8; blocks]);
        let only_cross_attention = match config.get("only_cross_attention") {
            Some(Value::Bool(b)) => vec![*b; blocks],
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => vec![false; blocks],
        };
        let get_f = |k: &str, d: f64| config.get(k).and_then(Value::as_f64).unwrap_or(d);
        Ok(Self {
            heads,
            groups: config
                .get("norm_num_groups")
                .and_then(Value::as_u64)
                .map_or(32, |v| v as usize),
            eps: get_f("norm_eps", 1e-5),
            flip_sin_to_cos: config
                .get("flip_sin_to_cos")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            freq_shift: get_f("freq_shift", 0.0) as f32,
            only_cross_attention,
            time_cond_proj_dim: config
                .get("time_cond_proj_dim")
                .and_then(Value::as_u64)
                .map(|v| v as usize),
        })
    }
}

/// A level of the down or up path.
struct Level<B: Backend> {
    resnets: Vec<ResnetBlock<B>>,
    attentions: Vec<SpatialTransformer<B>>,
    /// Down path: strided convolution; up path: nearest upsampling, then
    /// this convolution.
    sampler: Option<Conv2d<B>>,
}

/// The middle block: resnet, (transformer, resnet)*.
struct Middle<B: Backend> {
    resnets: Vec<ResnetBlock<B>>,
    attentions: Vec<SpatialTransformer<B>>,
}

/// A `UNet2DConditionModel`.
pub struct UNet<B: Backend> {
    time_linear_1: Linear<B>,
    time_linear_2: Linear<B>,
    time_cond_proj: Option<Linear<B>>,
    time_channels: usize,
    conv_in: Conv2d<B>,
    down: Vec<Level<B>>,
    middle: Option<Middle<B>>,
    up: Vec<Level<B>>,
    norm_out: GroupNorm<B>,
    conv_out: Conv2d<B>,
    config: UNetConfig,
}

async fn load_level<S: WeightSource, B: Backend>(
    loader: &Loader<'_, S, B>,
    prefix: &str,
    heads: usize,
    config: &UNetConfig,
    only_cross: bool,
    down: bool,
) -> Result<Level<B>> {
    let mut resnets = Vec::new();
    while loader.has(&format!("{prefix}.resnets.{}.conv1.weight", resnets.len())) {
        let p = format!("{prefix}.resnets.{}", resnets.len());
        resnets.push(ResnetBlock::load(loader, &p, config.groups, config.eps).await?);
    }
    let mut attentions = Vec::new();
    while loader.has(&format!(
        "{prefix}.attentions.{}.norm.weight",
        attentions.len()
    )) {
        let p = format!("{prefix}.attentions.{}", attentions.len());
        attentions
            .push(SpatialTransformer::load(loader, &p, heads, config.groups, only_cross).await?);
    }
    if resnets.is_empty() || !(attentions.is_empty() || attentions.len() == resnets.len()) {
        return Err(ModelError::Weights(format!(
            "`{prefix}`: {} resnets and {} attentions",
            resnets.len(),
            attentions.len()
        )));
    }
    let sampler_name = if down {
        format!("{prefix}.downsamplers.0.conv")
    } else {
        format!("{prefix}.upsamplers.0.conv")
    };
    let sampler = if loader.has(&format!("{sampler_name}.weight")) {
        let stride = if down { 2 } else { 1 };
        Some(Conv2d::load(loader, &sampler_name, stride, 1).await?)
    } else {
        None
    };
    Ok(Level {
        resnets,
        attentions,
        sampler,
    })
}

impl<B: Backend> UNet<B> {
    /// Loads the UNet's weights with the settings of `config`.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        let config = UNetConfig::from_json(config)?;
        let mut down = Vec::new();
        while loader.has(&format!(
            "down_blocks.{}.resnets.0.conv1.weight",
            down.len()
        )) {
            let i = down.len();
            let heads = config.heads.get(i).copied().unwrap_or(8);
            let only_cross = config.only_cross_attention.get(i).copied().unwrap_or(false);
            down.push(
                load_level(
                    loader,
                    &format!("down_blocks.{i}"),
                    heads,
                    &config,
                    only_cross,
                    true,
                )
                .await?,
            );
        }
        if down.is_empty() {
            return Err(ModelError::Weights("UNet without down blocks".to_owned()));
        }
        let middle = if loader.has("mid_block.resnets.0.conv1.weight") {
            let mut resnets = Vec::new();
            while loader.has(&format!("mid_block.resnets.{}.conv1.weight", resnets.len())) {
                let p = format!("mid_block.resnets.{}", resnets.len());
                resnets.push(ResnetBlock::load(loader, &p, config.groups, config.eps).await?);
            }
            let heads = config.heads.last().copied().unwrap_or(8);
            let mut attentions = Vec::new();
            while loader.has(&format!(
                "mid_block.attentions.{}.norm.weight",
                attentions.len()
            )) {
                let p = format!("mid_block.attentions.{}", attentions.len());
                attentions
                    .push(SpatialTransformer::load(loader, &p, heads, config.groups, false).await?);
            }
            if resnets.len() != attentions.len() + 1 {
                return Err(ModelError::Weights(format!(
                    "middle block: {} resnets and {} attentions",
                    resnets.len(),
                    attentions.len()
                )));
            }
            Some(Middle {
                resnets,
                attentions,
            })
        } else {
            None
        };
        let mut up = Vec::new();
        let reversed_heads: Vec<usize> = config.heads.iter().rev().copied().collect();
        let reversed_cross: Vec<bool> = config.only_cross_attention.iter().rev().copied().collect();
        while loader.has(&format!("up_blocks.{}.resnets.0.conv1.weight", up.len())) {
            let i = up.len();
            let heads = reversed_heads.get(i).copied().unwrap_or(8);
            let only_cross = reversed_cross.get(i).copied().unwrap_or(false);
            up.push(
                load_level(
                    loader,
                    &format!("up_blocks.{i}"),
                    heads,
                    &config,
                    only_cross,
                    false,
                )
                .await?,
            );
        }
        let skips: usize = 1 + down
            .iter()
            .map(|l| l.resnets.len() + usize::from(l.sampler.is_some()))
            .sum::<usize>();
        let consumed: usize = up.iter().map(|l| l.resnets.len()).sum();
        if skips != consumed {
            return Err(ModelError::Weights(format!(
                "the up path reads {consumed} skip connections, the down path makes {skips}"
            )));
        }
        let time_linear_1 = Linear::load(loader, "time_embedding.linear_1").await?;
        let time_channels = time_linear_1.in_features();
        let time_cond_proj = if loader.has("time_embedding.cond_proj.weight") {
            Some(Linear::load(loader, "time_embedding.cond_proj").await?)
        } else {
            None
        };
        if time_cond_proj.is_some() != config.time_cond_proj_dim.is_some() {
            return Err(ModelError::Weights(
                "`time_cond_proj_dim` and `time_embedding.cond_proj` disagree".to_owned(),
            ));
        }
        Ok(Self {
            time_linear_1,
            time_linear_2: Linear::load(loader, "time_embedding.linear_2").await?,
            time_cond_proj,
            time_channels,
            conv_in: Conv2d::load_same(loader, "conv_in").await?,
            down,
            middle,
            up,
            norm_out: GroupNorm::load(loader, "conv_norm_out", config.groups, config.eps).await?,
            conv_out: Conv2d::load_same(loader, "conv_out").await?,
            config,
        })
    }

    /// Latent channels in and out.
    pub fn in_channels(&self) -> usize {
        self.conv_in.in_channels
    }

    /// The factor latent sizes must be a multiple of (2 per strided
    /// convolution).
    pub fn size_multiple(&self) -> usize {
        1 << self.down.iter().filter(|l| l.sampler.is_some()).count()
    }

    /// Width of the LCM guidance embedding, for distilled models that take
    /// the guidance scale as an input.
    pub fn guidance_embedding_dim(&self) -> Option<usize> {
        self.config.time_cond_proj_dim
    }

    /// The network's prediction for `latents` (`[h * w, channels]`) at
    /// `timestep`, conditioned on `context` (the text encoder's hidden
    /// states) and, for LCM models, on a guidance scale.
    pub fn forward(
        &self,
        b: &B,
        latents: &Image<B>,
        timestep: f32,
        context: &B::Tensor,
        guidance: Option<f32>,
    ) -> Result<Image<B>> {
        let multiple = self.size_multiple();
        if !latents.height.is_multiple_of(multiple) || !latents.width.is_multiple_of(multiple) {
            return Err(ModelError::State(format!(
                "latents of {}x{} are not a multiple of {multiple}",
                latents.height, latents.width
            )));
        }
        // Timestep embedding: sinusoids, (+ guidance), linear, SiLU, linear.
        let t = timestep_embedding(
            timestep,
            self.time_channels,
            self.config.flip_sin_to_cos,
            self.config.freq_shift,
        );
        let mut t = b.tensor(&t, [1, self.time_channels]).map_err(backend)?;
        if let (Some(proj), Some(dim)) = (&self.time_cond_proj, self.config.time_cond_proj_dim) {
            let w = guidance_embedding(guidance.unwrap_or(1.0), dim);
            let w = b.tensor(&w, [1, dim]).map_err(backend)?;
            t = proj.forward_residual(b, &w, &t, None)?;
        }
        let t = self.time_linear_1.forward(b, &t)?;
        let t = b.unary(&t, Unary::Silu).map_err(backend)?;
        let temb = self.time_linear_2.forward(b, &t)?;
        // Every ResNet block applies SiLU to the embedding first.
        let temb = b.unary(&temb, Unary::Silu).map_err(backend)?;

        let mut h = self.conv_in.forward(b, latents)?;
        let mut skips = vec![h.clone()];
        for level in &self.down {
            for (i, resnet) in level.resnets.iter().enumerate() {
                h = resnet.forward(b, &h, Some(&temb))?;
                if let Some(attn) = level.attentions.get(i) {
                    h = attn.forward(b, &h, context)?;
                }
                skips.push(h.clone());
            }
            if let Some(conv) = &level.sampler {
                h = conv.forward(b, &h)?;
                skips.push(h.clone());
            }
        }
        if let Some(mid) = &self.middle {
            h = mid.resnets[0].forward(b, &h, Some(&temb))?;
            for (attn, resnet) in mid.attentions.iter().zip(&mid.resnets[1..]) {
                h = attn.forward(b, &h, context)?;
                h = resnet.forward(b, &h, Some(&temb))?;
            }
        }
        for level in &self.up {
            for (i, resnet) in level.resnets.iter().enumerate() {
                let skip = skips
                    .pop()
                    .ok_or_else(|| ModelError::State("no skip connection left".to_owned()))?;
                if (skip.height, skip.width) != (h.height, h.width) {
                    return Err(ModelError::State(format!(
                        "skip connection of {}x{} for {}x{}",
                        skip.height, skip.width, h.height, h.width
                    )));
                }
                let joined = b.concat_cols(&[h.data, skip.data]).map_err(backend)?;
                h = Image {
                    data: joined,
                    height: skip.height,
                    width: skip.width,
                };
                h = resnet.forward(b, &h, Some(&temb))?;
                if let Some(attn) = level.attentions.get(i) {
                    h = attn.forward(b, &h, context)?;
                }
            }
            if let Some(conv) = &level.sampler {
                let data = b
                    .upsample_nearest(&h.data, h.height, h.width, 2)
                    .map_err(backend)?;
                let up = Image {
                    data,
                    height: h.height * 2,
                    width: h.width * 2,
                };
                h = conv.forward(b, &up)?;
            }
        }
        let h = self.norm_out.forward(b, &h, true)?;
        self.conv_out.forward(b, &h)
    }
}
