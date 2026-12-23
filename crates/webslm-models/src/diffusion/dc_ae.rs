//! The decoder of a deep compression autoencoder (`AutoencoderDC`, DC-AE):
//! 32 latent channels per 32x32 pixels, Sana's image decoder.
//!
//! From the latents (plus a channel-repeating shortcut) the decoder runs
//! levels from the deepest up: each level but the deepest first upsamples
//! (nearest, then a 3x3 convolution, plus a pixel-shuffle shortcut of its
//! input), then runs its blocks: `ResBlock`s (3x3 convolution, SiLU, 3x3
//! convolution, RMSNorm, residual) on the shallow levels, `EfficientViT`
//! blocks on the deep ones (multi-scale ReLU linear attention over the
//! image, then a `GLUMBConv` feed-forward). A final RMSNorm, ReLU and 3x3
//! convolution give the pixels.

// After huggingface/diffusers (src/diffusers/models/autoencoders/
// autoencoder_dc.py, attention_processor.py `SanaMultiscaleLinearAttention`,
// transformers/sana_transformer.py `GLUMBConv`), licensed under Apache-2.0,
// itself after mit-han-lab/efficientvit (Apache-2.0). See THIRD_PARTY.md.

use serde_json::Value;
use webslm_core::size::product;
use webslm_core::{HostWeight, WeightFormat, WeightSource};
use webslm_ops::{Backend, Conv2dParams, LinearAttentionParams, Unary};

use super::layers::{Conv2d, Image};
use super::{MAX_LEVELS, size_field};
use crate::blocks::{Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// RMSNorm over the channels with a weight and a bias (`eps` 1e-5).
struct ChannelNorm<B: Backend> {
    weight: B::Tensor,
    bias: Option<B::Tensor>,
}

impl<B: Backend> ChannelNorm<B> {
    async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: loader.vector(&format!("{prefix}.weight")).await?,
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
        })
    }

    fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        let y = b.rms_norm(x, &self.weight, 1e-5, false).map_err(backend)?;
        match &self.bias {
            Some(bias) => b.add(&y, bias).map_err(backend),
            None => Ok(y),
        }
    }
}

/// A depthwise convolution's weight and bias.
struct Depthwise<B: Backend> {
    weight: B::Tensor,
    bias: Option<B::Tensor>,
    channels: usize,
    kernel: usize,
}

impl<B: Backend> Depthwise<B> {
    async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, prefix: &str) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let shape = loader.shape(&name)?;
        let [channels, 1, k, k2] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected [channels, 1, k, k]"
            )));
        };
        if k != k2 || k == 0 {
            return Err(ModelError::Weights(format!(
                "`{name}`: {k}x{k2} kernels are not supported"
            )));
        }
        Ok(Self {
            weight: loader.tensor(&name, channels, k * k).await?,
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
            channels,
            kernel: k,
        })
    }

    fn forward(&self, b: &B, x: &Image<B>) -> Result<Image<B>> {
        let p = Conv2dParams::same(x.height, x.width, self.channels, self.kernel);
        let y = b
            .depthwise_conv2d(&x.data, &self.weight, self.bias.as_ref(), &p)
            .map_err(backend)?;
        Ok(x.with(y))
    }
}

/// `GLUMBConv` with its RMSNorm and residual: 1x1 expansion, SiLU, 3x3
/// depthwise convolution, `x · silu(gate)`, 1x1 projection.
struct GluMbConv<B: Backend> {
    inverted: Linear<B>,
    depth: Depthwise<B>,
    point: Linear<B>,
    norm: Option<ChannelNorm<B>>,
}

impl<B: Backend> GluMbConv<B> {
    async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, prefix: &str) -> Result<Self> {
        let p = |n: &str| format!("{prefix}.{n}");
        let norm = if loader.has(&p("norm.weight")) {
            Some(ChannelNorm::load(loader, &p("norm")).await?)
        } else {
            None
        };
        Ok(Self {
            inverted: Linear::load_flattened(loader, &p("conv_inverted")).await?,
            depth: Depthwise::load(loader, &p("conv_depth")).await?,
            point: Linear::load_flattened(loader, &p("conv_point")).await?,
            norm,
        })
    }

    /// `x + norm(glu(x))`. Each intermediate is dropped as soon as the
    /// next is recorded, so that its buffer can be reused (the expansion is
    /// 8 times as wide as the block).
    fn forward(&self, b: &B, x: &Image<B>) -> Result<Image<B>> {
        let mut h = x.with(self.inverted.forward(b, &x.data)?);
        h = h.with(b.unary(&h.data, Unary::Silu).map_err(backend)?);
        h = self.depth.forward(b, &h)?;
        let half = self.depth.channels / 2;
        let mut parts = b.split_cols(&h.data, &[half, half]).map_err(backend)?;
        drop(h);
        let gate = b.unary(&parts[1], Unary::Silu).map_err(backend)?;
        let mut y = b.mul(&parts[0], &gate).map_err(backend)?;
        parts.clear();
        drop(gate);
        y = self.point.forward(b, &y)?;
        if let Some(norm) = &self.norm {
            y = norm.forward(b, &y)?;
        }
        Ok(x.with(b.add(&y, &x.data).map_err(backend)?))
    }
}

/// `SanaMultiscaleLinearAttention` with its residual: q, k, v (whose
/// channels hold, head after head, a query, a key and a value of 32 values
/// each), a multi-scale copy of them (5x5 depthwise, then a grouped 1x1
/// convolution, stored here as a block-diagonal matrix), ReLU linear
/// attention over both sets of heads, the output projection and an
/// RMSNorm.
struct MultiscaleAttention<B: Backend> {
    qkv: Linear<B>,
    scales: Vec<(Depthwise<B>, Linear<B>)>,
    out: Linear<B>,
    norm: ChannelNorm<B>,
    head_dim: usize,
}

/// Most values of a grouped convolution stored as a dense matrix (8192
/// channels; DC-AE's widest has 3072).
const MAX_DENSE: u64 = 1 << 26;

/// A grouped 1x1 convolution (`[out, in / groups, 1, 1]`, `groups` groups)
/// as a dense block-diagonal matrix.
async fn grouped_pointwise<S: WeightSource, B: Backend>(
    loader: &Loader<'_, S, B>,
    prefix: &str,
    group_size: usize,
) -> Result<Linear<B>> {
    let name = format!("{prefix}.weight");
    let shape = loader.shape(&name)?;
    let [out, per_group, 1, 1] = shape[..] else {
        return Err(ModelError::Weights(format!(
            "`{name}` has shape {shape:?}, expected [out, in / groups, 1, 1]"
        )));
    };
    if per_group != group_size || !out.is_multiple_of(group_size) {
        return Err(ModelError::Weights(format!(
            "`{name}`: groups of {per_group} inputs, expected {group_size}"
        )));
    }
    if product(&[out, out]) > MAX_DENSE {
        return Err(ModelError::Weights(format!(
            "`{name}`: a grouped convolution of {out} channels is too large"
        )));
    }
    let values = loader.checkpoint.read_f32(&name).await?;
    let mut dense = vec![0f32; out * out];
    for o in 0..out {
        let group = o / group_size;
        for i in 0..group_size {
            dense[o * out + group * group_size + i] = values[o * group_size + i];
        }
    }
    // Mostly zeros: kept in floats (f16 at most) whatever the load format.
    let format = match loader.stored_format() {
        WeightFormat::F32 => WeightFormat::F32,
        _ => WeightFormat::F16,
    };
    let host = HostWeight::from_f32(out, out, &dense, format)
        .map_err(|e| ModelError::Weights(format!("`{name}`: {e}")))?;
    let weight = loader.backend.upload_weight(host).map_err(backend)?;
    Ok(Linear::from_weight(weight, None, out, out, prefix, format))
}

impl<B: Backend> MultiscaleAttention<B> {
    async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        head_dim: usize,
    ) -> Result<Self> {
        let p = |n: &str| format!("{prefix}.{n}");
        let (qkv, _) = Linear::load_stacked(loader, &[p("to_q"), p("to_k"), p("to_v")]).await?;
        let mut scales = Vec::new();
        while loader.has(&p(&format!(
            "to_qkv_multiscale.{}.proj_in.weight",
            scales.len()
        ))) {
            let s = p(&format!("to_qkv_multiscale.{}", scales.len()));
            scales.push((
                Depthwise::load(loader, &format!("{s}.proj_in")).await?,
                grouped_pointwise(loader, &format!("{s}.proj_out"), head_dim).await?,
            ));
        }
        let out = Linear::load(loader, &p("to_out")).await?;
        let width = qkv.out_features();
        if head_dim == 0
            || !width.is_multiple_of(3 * head_dim)
            || out.in_features() != width / 3 * (1 + scales.len())
        {
            return Err(ModelError::Weights(format!(
                "`{prefix}`: q, k, v of {width} for heads of {head_dim} and an output of {}",
                out.in_features()
            )));
        }
        Ok(Self {
            qkv,
            scales,
            out,
            norm: ChannelNorm::load(loader, &p("norm_out")).await?,
            head_dim,
        })
    }

    /// `x + norm(out(attention(qkv(x))))`.
    fn forward(&self, b: &B, x: &Image<B>) -> Result<Image<B>> {
        let qkv = x.with(self.qkv.forward(b, &x.data)?);
        let mut sets = vec![qkv.data.clone()];
        for (depth, point) in &self.scales {
            let h = depth.forward(b, &qkv)?;
            sets.push(point.forward(b, &h.data)?);
        }
        let all = if sets.len() == 1 {
            sets.pop().unwrap_or_else(|| qkv.data.clone())
        } else {
            b.concat_cols(&sets).map_err(backend)?
        };
        // Heads of `[q | k | v]`, 3 · head_dim channels each.
        let pixels = x.height * x.width;
        let d = self.head_dim;
        let width = b.shape(&all)[1];
        let heads = width / (3 * d);
        let per_head = b.reshape(&all, [pixels * heads, 3 * d]).map_err(backend)?;
        let part = |i: usize| -> Result<B::Tensor> {
            let t = b.slice_cols(&per_head, i * d, d).map_err(backend)?;
            b.reshape(&t, [pixels, heads * d]).map_err(backend)
        };
        let q = b.unary(&part(0)?, Unary::Relu).map_err(backend)?;
        let k = b.unary(&part(1)?, Unary::Relu).map_err(backend)?;
        let v = part(2)?;
        let params = LinearAttentionParams {
            num_heads: heads,
            head_dim: d,
            eps: 1e-15,
        };
        let h = b.linear_attention(&q, &k, &v, &params).map_err(backend)?;
        let h = self.out.forward(b, &h)?;
        let h = self.norm.forward(b, &h)?;
        Ok(x.with(b.add(&h, &x.data).map_err(backend)?))
    }
}

/// One block of a decoder level.
enum DcBlock<B: Backend> {
    /// `ResBlock`: conv, SiLU, conv (no bias), RMSNorm, residual.
    Res {
        conv1: Conv2d<B>,
        conv2: Conv2d<B>,
        norm: ChannelNorm<B>,
    },
    /// `EfficientViTBlock`: attention, then `GLUMBConv`.
    Vit {
        attention: MultiscaleAttention<B>,
        ff: GluMbConv<B>,
    },
}

impl<B: Backend> DcBlock<B> {
    fn forward(&self, b: &B, x: &Image<B>) -> Result<Image<B>> {
        match self {
            Self::Res { conv1, conv2, norm } => {
                // Reassigned so that each intermediate's buffer returns to
                // the pool once the next is recorded.
                let mut h = conv1.forward(b, x)?;
                h = h.with(b.unary(&h.data, Unary::Silu).map_err(backend)?);
                h = conv2.forward(b, &h)?;
                let y = norm.forward(b, &h.data)?;
                drop(h);
                Ok(x.with(b.add(&y, &x.data).map_err(backend)?))
            }
            Self::Vit { attention, ff } => {
                let h = attention.forward(b, x)?;
                ff.forward(b, &h)
            }
        }
    }
}

/// Puts four `[h * w, c]` images, one per position `(i, j)` of each 2x2
/// output cell (`parts[2 * i + j]`), into one `[2h * 2w, c]` image.
fn interleave<B: Backend>(b: &B, parts: [&B::Tensor; 4], h: usize, w: usize) -> Result<B::Tensor> {
    let c = b.shape(parts[0])[1];
    let row = |i: usize| -> Result<B::Tensor> {
        // Pixels `(y, 2x + j)`: the two columns side by side, then each
        // pair of values as two pixels.
        let pair = b
            .concat_cols(&[parts[2 * i].clone(), parts[2 * i + 1].clone()])
            .map_err(backend)?;
        b.reshape(&pair, [h, 2 * w * c]).map_err(backend)
    };
    let rows = b.concat_cols(&[row(0)?, row(1)?]).map_err(backend)?;
    b.reshape(&rows, [4 * h * w, c]).map_err(backend)
}

/// `DCUpBlock2d` with interpolation: nearest upsampling and a 3x3
/// convolution, plus the shortcut `pixel_shuffle(repeat_interleave(x))`.
struct UpSample<B: Backend> {
    conv: Conv2d<B>,
}

impl<B: Backend> UpSample<B> {
    fn forward(&self, b: &B, x: &Image<B>) -> Result<Image<B>> {
        let (h, w) = (x.height, x.width);
        let up = b.upsample_nearest(&x.data, h, w, 2).map_err(backend)?;
        let up = Image {
            data: up,
            height: 2 * h,
            width: 2 * w,
        };
        let y = self.conv.forward(b, &up)?;
        let cin = x.channels(b);
        let cout = self.conv.out_channels;
        // Output channel c of sub-pixel (i, j) reads input channel
        // `(4c + 2i + j) / repeats`, `repeats = 4 · cout / cin`.
        let shortcut = if cout == cin {
            // Every sub-pixel reads channel c: nearest upsampling.
            up.data
        } else if cin == 2 * cout {
            drop(up);
            // Sub-pixel row i reads channel 2c + i.
            let pairs = b.reshape(&x.data, [h * w * cout, 2]).map_err(backend)?;
            let mut rows = Vec::with_capacity(2);
            for i in 0..2 {
                let t = b.slice_cols(&pairs, i, 1).map_err(backend)?;
                rows.push(b.reshape(&t, [h * w, cout]).map_err(backend)?);
            }
            interleave(b, [&rows[0], &rows[0], &rows[1], &rows[1]], h, w)?
        } else if cin == 4 * cout {
            drop(up);
            // Sub-pixel (i, j) reads channel 4c + 2i + j.
            let quads = b.reshape(&x.data, [h * w * cout, 4]).map_err(backend)?;
            let mut parts = Vec::with_capacity(4);
            for s in 0..4 {
                let t = b.slice_cols(&quads, s, 1).map_err(backend)?;
                parts.push(b.reshape(&t, [h * w, cout]).map_err(backend)?);
            }
            interleave(b, [&parts[0], &parts[1], &parts[2], &parts[3]], h, w)?
        } else {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "DC-AE upsampling from {cin} to {cout} channels"
            )));
        };
        Ok(y.with(b.add(&y.data, &shortcut).map_err(backend)?))
    }
}

/// A decoder level: an optional upsampling, then blocks.
struct Level<B: Backend> {
    upsample: Option<UpSample<B>>,
    blocks: Vec<DcBlock<B>>,
}

/// The DC-AE decoder.
pub struct DcDecoder<B: Backend> {
    conv_in: Conv2d<B>,
    /// Channel repeats of the input shortcut (0: none).
    in_repeats: usize,
    /// Deepest level first.
    levels: Vec<Level<B>>,
    norm_out: ChannelNorm<B>,
    conv_out: Conv2d<B>,
    pub scaling_factor: f32,
    pub latent_channels: usize,
    /// Pixels per latent along each axis.
    pub scale: usize,
}

fn strings(config: &Value, key: &str) -> Option<Vec<String>> {
    match config.get(key)? {
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(a) => a.iter().map(|v| v.as_str().map(str::to_owned)).collect(),
        _ => None,
    }
}

impl<B: Backend> DcDecoder<B> {
    /// Loads `decoder.*` as `config` describes it (`decoder_block_types`,
    /// `decoder_block_out_channels`, `attention_head_dim`, ...); the
    /// number of blocks per level comes from the weights.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        let types = strings(config, "decoder_block_types").unwrap_or_default();
        let levels_count = config
            .get("decoder_block_out_channels")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        if levels_count == 0 || levels_count > MAX_LEVELS {
            return Err(ModelError::Weights(format!(
                "AutoencoderDC with {levels_count} levels in decoder_block_out_channels"
            )));
        }
        let type_of = |i: usize| -> &str {
            match types.len() {
                0 => "ResBlock",
                1 => &types[0],
                _ => types.get(i).map_or("ResBlock", String::as_str),
            }
        };
        for key in ["decoder_act_fns", "decoder_norm_types"] {
            if let Some(values) = strings(config, key) {
                let expected = if key == "decoder_act_fns" {
                    "silu"
                } else {
                    "rms_norm"
                };
                if values.iter().any(|v| v != expected) {
                    return Err(ModelError::UnsupportedArchitecture(format!(
                        "AutoencoderDC with {key} {values:?}"
                    )));
                }
            }
        }
        let upsample_type = config
            .get("upsample_block_type")
            .and_then(Value::as_str)
            .unwrap_or("pixel_shuffle");
        if upsample_type != "interpolate" {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "AutoencoderDC with `{upsample_type}` upsampling"
            )));
        }
        let head_dim = size_field(config, "attention_head_dim")?.unwrap_or(32);
        let conv_in = Conv2d::load_same(loader, "decoder.conv_in").await?;
        let latent_channels = conv_in.in_channels;
        let in_shortcut = config
            .get("decoder_in_shortcut")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let in_repeats = if in_shortcut {
            conv_in.out_channels / latent_channels.max(1)
        } else {
            0
        };
        // `up_blocks.{i}` is level i; levels below the deepest start with
        // their upsampling (`.0`).
        let mut levels = Vec::with_capacity(levels_count);
        for i in (0..levels_count).rev() {
            let p = format!("decoder.up_blocks.{i}");
            let upsample = if i + 1 < levels_count {
                Some(UpSample {
                    conv: Conv2d::load_same(loader, &format!("{p}.0.conv")).await?,
                })
            } else {
                None
            };
            let first = usize::from(upsample.is_some());
            let mut blocks = Vec::new();
            loop {
                let q = format!("{p}.{}", first + blocks.len());
                let block = match type_of(i) {
                    "ResBlock" if loader.has(&format!("{q}.conv1.weight")) => DcBlock::Res {
                        conv1: Conv2d::load_same(loader, &format!("{q}.conv1")).await?,
                        conv2: Conv2d::load_same(loader, &format!("{q}.conv2")).await?,
                        norm: ChannelNorm::load(loader, &format!("{q}.norm")).await?,
                    },
                    "EfficientViTBlock" if loader.has(&format!("{q}.attn.to_q.weight")) => {
                        DcBlock::Vit {
                            attention: MultiscaleAttention::load(
                                loader,
                                &format!("{q}.attn"),
                                head_dim,
                            )
                            .await?,
                            ff: GluMbConv::load(loader, &format!("{q}.conv_out")).await?,
                        }
                    }
                    "ResBlock" | "EfficientViTBlock" => break,
                    other => {
                        return Err(ModelError::UnsupportedArchitecture(format!(
                            "AutoencoderDC block `{other}`"
                        )));
                    }
                };
                blocks.push(block);
            }
            levels.push(Level { upsample, blocks });
        }
        if !loader.has("decoder.conv_out.weight") {
            return Err(ModelError::UnsupportedArchitecture(
                "AutoencoderDC without a final convolution".to_owned(),
            ));
        }
        Ok(Self {
            conv_in,
            in_repeats,
            levels,
            norm_out: ChannelNorm::load(loader, "decoder.norm_out").await?,
            conv_out: Conv2d::load_same(loader, "decoder.conv_out").await?,
            scaling_factor: config
                .get("scaling_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32,
            latent_channels,
            scale: 1 << (levels_count - 1),
        })
    }

    /// Decodes `latents` (already divided by the scaling factor) into
    /// `[H * W, 3]` values in about `[-1, 1]`.
    pub fn forward(&self, b: &B, latents: &Image<B>) -> Result<Image<B>> {
        let mut h = self.conv_in.forward(b, latents)?;
        if self.in_repeats > 0 {
            // `repeat_interleave` of the channels: each latent channel
            // repeated `in_repeats` times in a row.
            let pixels = latents.height * latents.width;
            let c = self.latent_channels;
            let column = b.reshape(&latents.data, [pixels * c, 1]).map_err(backend)?;
            let copies = vec![column; self.in_repeats];
            let repeated = b.concat_cols(&copies).map_err(backend)?;
            let repeated = b
                .reshape(&repeated, [pixels, c * self.in_repeats])
                .map_err(backend)?;
            h = h.with(b.add(&h.data, &repeated).map_err(backend)?);
        }
        for level in &self.levels {
            if let Some(up) = &level.upsample {
                h = up.forward(b, &h)?;
            }
            for block in &level.blocks {
                h = block.forward(b, &h)?;
            }
        }
        let (height, width) = (h.height, h.width);
        let mut n = self.norm_out.forward(b, &h.data)?;
        drop(h);
        n = b.unary(&n, Unary::Relu).map_err(backend)?;
        self.conv_out.forward(
            b,
            &Image {
                data: n,
                height,
                width,
            },
        )
    }
}
