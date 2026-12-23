//! Image decoders: latents to pixels.
//!
//! - [`TinyDecoder`]: `AutoencoderTiny` (TAESD), a stack of 3x3
//!   convolutions, ReLU blocks and nearest upsamplings, ~1.2M parameters;
//!   fast enough for previews and the decoder SDXS ships with.
//! - [`KlDecoder`]: the decoder of `AutoencoderKL`, Stable Diffusion's
//!   full VAE: ResNet blocks, a middle self-attention and upsamplings.
//! - [`DcDecoder`]: the decoder of `AutoencoderDC` (DC-AE, Sana's), 32
//!   pixels per latent ([`super::dc_ae`]).

// After huggingface/diffusers (src/diffusers/models/autoencoders/vae.py,
// autoencoder_tiny.py, autoencoder_kl.py), Apache-2.0, madebyollin/taesd
// (taesd.py), MIT, and huggingface/candle (candle-transformers/src/models/
// stable_diffusion/vae.rs), MIT OR Apache-2.0. See THIRD_PARTY.md.

use serde_json::Value;
use webslm_core::WeightSource;
use webslm_core::size::{clamped, product};
use webslm_ops::{Backend, Unary};

use super::dc_ae::DcDecoder;
use super::layers::{Attention, Conv2d, GroupNorm, Image, ResnetBlock};
use super::size_field;
use crate::blocks::{Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// One layer of `DecoderTiny.layers`.
enum TinyLayer<B: Backend> {
    Conv(Conv2d<B>),
    Relu,
    Upsample(usize),
    /// `AutoencoderTinyBlock`: ReLU(conv, ReLU, conv, ReLU, conv) + skip.
    Block {
        convs: [Conv2d<B>; 3],
        skip: Option<Linear<B>>,
    },
}

/// The decoder of `AutoencoderTiny` (TAESD).
pub struct TinyDecoder<B: Backend> {
    layers: Vec<TinyLayer<B>>,
    /// Divisor of the latents before decoding (`scaling_factor`).
    pub scaling_factor: f32,
    pub latent_channels: usize,
}

fn usize_list(config: &Value, key: &str) -> Option<Vec<usize>> {
    config
        .get(key)?
        .as_array()?
        .iter()
        .map(|v| v.as_u64().map(clamped))
        .collect()
}

impl<B: Backend> TinyDecoder<B> {
    /// Loads `decoder.layers.*`, laid out as `config` (`num_decoder_blocks`,
    /// `upsampling_scaling_factor`) describes.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        let blocks = usize_list(config, "num_decoder_blocks").unwrap_or_else(|| vec![3, 3, 3, 1]);
        let factor = size_field(config, "upsampling_scaling_factor")?.unwrap_or(2);
        let act = config
            .get("act_fn")
            .and_then(Value::as_str)
            .unwrap_or("relu");
        if act != "relu" {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "AutoencoderTiny with `{act}`"
            )));
        }
        let mut layers = Vec::new();
        let name = |i: usize| format!("decoder.layers.{i}");
        // The order of `DecoderTiny.__init__`: conv, act, then per level
        // its blocks, an upsampling (all levels but the last) and a conv.
        layers.push(TinyLayer::Conv(Conv2d::load_same(loader, &name(0)).await?));
        layers.push(TinyLayer::Relu);
        for (level, &count) in blocks.iter().enumerate() {
            for _ in 0..count {
                let p = name(layers.len());
                let convs = [
                    Conv2d::load_same(loader, &format!("{p}.conv.0")).await?,
                    Conv2d::load_same(loader, &format!("{p}.conv.2")).await?,
                    Conv2d::load_same(loader, &format!("{p}.conv.4")).await?,
                ];
                let skip = if loader.has(&format!("{p}.skip.weight")) {
                    Some(Linear::load_flattened(loader, &format!("{p}.skip")).await?)
                } else {
                    None
                };
                layers.push(TinyLayer::Block { convs, skip });
            }
            if level + 1 < blocks.len() {
                layers.push(TinyLayer::Upsample(factor));
            }
            layers.push(TinyLayer::Conv(
                Conv2d::load_same(loader, &name(layers.len())).await?,
            ));
        }
        let first = match &layers[0] {
            TinyLayer::Conv(c) => c.in_channels,
            _ => 0,
        };
        Ok(Self {
            layers,
            scaling_factor: config
                .get("scaling_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32,
            latent_channels: first,
        })
    }

    /// Decodes `latents` (already divided by the scaling factor and
    /// clamped by [`webslm_core::diffusion::tiny_decoder_clamp`]) into
    /// `[H * W, 3]` values in `[0, 1]` (before `· 2 - 1`).
    pub fn forward(&self, b: &B, latents: &Image<B>) -> Result<Image<B>> {
        let mut x = latents.clone();
        for layer in &self.layers {
            x = match layer {
                TinyLayer::Conv(c) => c.forward(b, &x)?,
                TinyLayer::Relu => x.with(b.unary(&x.data, Unary::Relu).map_err(backend)?),
                TinyLayer::Upsample(f) => Image {
                    data: b
                        .upsample_nearest(&x.data, x.height, x.width, *f)
                        .map_err(backend)?,
                    height: x.height * f,
                    width: x.width * f,
                },
                TinyLayer::Block { convs, skip } => {
                    let h = convs[0].forward(b, &x)?;
                    let h = h.with(b.unary(&h.data, Unary::Relu).map_err(backend)?);
                    let h = convs[1].forward(b, &h)?;
                    let h = h.with(b.unary(&h.data, Unary::Relu).map_err(backend)?);
                    let h = convs[2].forward(b, &h)?;
                    let s = match skip {
                        Some(s) => s.forward(b, &x.data)?,
                        None => x.data.clone(),
                    };
                    let sum = b.add(&h.data, &s).map_err(backend)?;
                    h.with(b.unary(&sum, Unary::Relu).map_err(backend)?)
                }
            };
        }
        Ok(x)
    }
}

/// A decoder level: resnets, then an optional upsampling convolution.
type UpLevel<B> = (Vec<ResnetBlock<B>>, Option<Conv2d<B>>);

/// The decoder of `AutoencoderKL`.
pub struct KlDecoder<B: Backend> {
    post_quant_conv: Option<Linear<B>>,
    conv_in: Conv2d<B>,
    mid_resnets: Vec<ResnetBlock<B>>,
    mid_norm: GroupNorm<B>,
    mid_attention: Attention<B>,
    up: Vec<UpLevel<B>>,
    norm_out: GroupNorm<B>,
    conv_out: Conv2d<B>,
    pub scaling_factor: f32,
    pub latent_channels: usize,
}

impl<B: Backend> KlDecoder<B> {
    /// Loads `post_quant_conv` and `decoder.*`.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        let groups = size_field(config, "norm_num_groups")?.unwrap_or(32);
        let eps = 1e-6;
        let post_quant_conv = if loader.has("post_quant_conv.weight") {
            Some(Linear::load_flattened(loader, "post_quant_conv").await?)
        } else {
            None
        };
        let conv_in = Conv2d::load_same(loader, "decoder.conv_in").await?;
        let mut mid_resnets = Vec::new();
        for i in 0..2 {
            mid_resnets.push(
                ResnetBlock::load(
                    loader,
                    &format!("decoder.mid_block.resnets.{i}"),
                    groups,
                    eps,
                )
                .await?,
            );
        }
        let attn = "decoder.mid_block.attentions.0";
        // One head over the whole width (`attention_head_dim` = channels).
        let mid_attention = Attention::load(loader, attn, 1, false).await?;
        let mid_norm = GroupNorm::load(loader, &format!("{attn}.group_norm"), groups, eps).await?;
        let mut up = Vec::new();
        while loader.has(&format!(
            "decoder.up_blocks.{}.resnets.0.conv1.weight",
            up.len()
        )) {
            let p = format!("decoder.up_blocks.{}", up.len());
            let mut resnets = Vec::new();
            while loader.has(&format!("{p}.resnets.{}.conv1.weight", resnets.len())) {
                let r = format!("{p}.resnets.{}", resnets.len());
                resnets.push(ResnetBlock::load(loader, &r, groups, eps).await?);
            }
            let sampler = format!("{p}.upsamplers.0.conv");
            let sampler = if loader.has(&format!("{sampler}.weight")) {
                Some(Conv2d::load_same(loader, &sampler).await?)
            } else {
                None
            };
            up.push((resnets, sampler));
        }
        let latent_channels = conv_in.in_channels;
        Ok(Self {
            post_quant_conv,
            conv_in,
            mid_resnets,
            mid_norm,
            mid_attention,
            up,
            norm_out: GroupNorm::load(loader, "decoder.conv_norm_out", groups, eps).await?,
            conv_out: Conv2d::load_same(loader, "decoder.conv_out").await?,
            scaling_factor: config
                .get("scaling_factor")
                .and_then(Value::as_f64)
                .unwrap_or(0.18215) as f32,
            latent_channels,
        })
    }

    /// Decodes `latents` (already divided by the scaling factor) into
    /// `[H * W, 3]` values in about `[-1, 1]`.
    pub fn forward(&self, b: &B, latents: &Image<B>) -> Result<Image<B>> {
        let z = match &self.post_quant_conv {
            Some(conv) => latents.with(conv.forward(b, &latents.data)?),
            None => latents.clone(),
        };
        let mut h = self.conv_in.forward(b, &z)?;
        h = self.mid_resnets[0].forward(b, &h, None)?;
        let normed = self.mid_norm.forward(b, &h, false)?;
        h = h.with(self.mid_attention.forward(b, &normed.data, None, &h.data)?);
        h = self.mid_resnets[1].forward(b, &h, None)?;
        for (resnets, sampler) in &self.up {
            for resnet in resnets {
                h = resnet.forward(b, &h, None)?;
            }
            if let Some(conv) = sampler {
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

/// The decoder of a pipeline.
pub enum Decoder<B: Backend> {
    Tiny(TinyDecoder<B>),
    Kl(Box<KlDecoder<B>>),
    Dc(Box<DcDecoder<B>>),
}

impl<B: Backend> Decoder<B> {
    /// Loads the decoder `config` (`_class_name`) describes.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        match webslm_core::diffusion::component_class(config) {
            Some("AutoencoderTiny") => Ok(Self::Tiny(TinyDecoder::load(loader, config).await?)),
            Some("AutoencoderKL") => Ok(Self::Kl(Box::new(KlDecoder::load(loader, config).await?))),
            Some("AutoencoderDC") => Ok(Self::Dc(Box::new(DcDecoder::load(loader, config).await?))),
            other => Err(ModelError::UnsupportedArchitecture(format!(
                "image decoder `{}`",
                other.unwrap_or("(no _class_name)")
            ))),
        }
    }

    /// `"tiny"`, `"kl"` or `"dc"`.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Tiny(_) => "tiny",
            Self::Kl(_) => "kl",
            Self::Dc(_) => "dc",
        }
    }

    /// Latent channels.
    pub fn latent_channels(&self) -> usize {
        match self {
            Self::Tiny(d) => d.latent_channels,
            Self::Kl(d) => d.latent_channels,
            Self::Dc(d) => d.latent_channels,
        }
    }

    /// Output pixels per latent along each axis, `None` when it does not
    /// fit.
    pub(crate) fn upsampling(&self) -> Option<usize> {
        let power = |factor: usize, levels: usize| factor.checked_pow(u32::try_from(levels).ok()?);
        match self {
            Self::Tiny(d) => d
                .layers
                .iter()
                .filter_map(|l| match l {
                    TinyLayer::Upsample(factor) => Some(*factor),
                    _ => None,
                })
                .try_fold(1usize, usize::checked_mul),
            Self::Kl(d) => power(
                2,
                d.up.iter().filter(|(_, sampler)| sampler.is_some()).count(),
            ),
            Self::Dc(d) => Some(d.scale),
        }
    }

    /// Decodes final latents (channels last, host values) into an `[H *
    /// W, 3]` image in `[-1, 1]` on the backend, then reads it back.
    pub async fn decode(
        &self,
        b: &B,
        latents: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let channels = self.latent_channels();
        let scale = match self {
            Self::Tiny(d) => d.scaling_factor,
            Self::Kl(d) => d.scaling_factor,
            Self::Dc(d) => d.scaling_factor,
        };
        let mut z: Vec<f32> = latents.iter().map(|v| v / scale).collect();
        if let Self::Tiny(_) = self {
            webslm_core::diffusion::tiny_decoder_clamp(&mut z);
        }
        let data = b.tensor(&z, [height * width, channels]).map_err(backend)?;
        let image = Image {
            data,
            height,
            width,
        };
        let out = match self {
            Self::Tiny(d) => d.forward(b, &image)?,
            Self::Kl(d) => d.forward(b, &image)?,
            Self::Dc(d) => d.forward(b, &image)?,
        };
        let mut values = b.read(&out.data).await.map_err(backend)?;
        let scale = self.upsampling().unwrap_or(0);
        let expected = product(&[height, scale, width, scale, 3]);
        if values.len() as u64 != expected {
            return Err(ModelError::Weights(format!(
                "the image decoder made {} values, expected {expected}",
                values.len()
            )));
        }
        if let Self::Tiny(_) = self {
            // `DecoderTiny` ends with `x · 2 - 1`.
            for v in &mut values {
                *v = *v * 2.0 - 1.0;
            }
        }
        Ok(values)
    }
}
