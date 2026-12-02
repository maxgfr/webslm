//! Layers shared by the UNet and the autoencoders: 2-D convolutions,
//! group norms, ResNet blocks, attention over pixels and the spatial
//! transformer, on images stored channels last (`[height * width,
//! channels]`).

// The structure follows huggingface/diffusers (src/diffusers/models/resnet.py,
// attention.py, transformers/transformer_2d.py), licensed under Apache-2.0,
// through its Rust port in huggingface/candle
// (candle-transformers/src/models/stable_diffusion), licensed under MIT OR
// Apache-2.0. See THIRD_PARTY.md.

use webslm_core::{HostWeight, WeightFormat, WeightSource};
use webslm_ops::{Backend, Conv2dParams, EncoderAttentionParams, Gelu, conv2d_weight_layout};

use crate::blocks::{LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// An image on the backend: `[height * width, channels]` and its size.
pub struct Image<B: Backend> {
    pub data: B::Tensor,
    pub height: usize,
    pub width: usize,
}

impl<B: Backend> Clone for Image<B> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            height: self.height,
            width: self.width,
        }
    }
}

impl<B: Backend> Image<B> {
    /// The same size with other pixel values.
    pub fn with(&self, data: B::Tensor) -> Self {
        Self {
            data,
            height: self.height,
            width: self.width,
        }
    }

    /// Number of channels.
    pub fn channels(&self, b: &B) -> usize {
        b.shape(&self.data)[1]
    }
}

/// The format a convolution weight of `cols` inputs is stored in: the load
/// format when its blocks tile the rows, else f16 (block formats need
/// rows of whole blocks; image models keep their convolutions in floats
/// anyway).
fn conv_format(format: WeightFormat, cols: usize) -> WeightFormat {
    match format {
        WeightFormat::F32 | WeightFormat::F16 | WeightFormat::BF16 => format,
        _ if cols.is_multiple_of(format.block_size()) => format,
        _ => WeightFormat::F16,
    }
}

/// A square 2-D convolution with an optional bias.
pub struct Conv2d<B: Backend> {
    weight: B::Weight,
    bias: Option<B::Tensor>,
    pub out_channels: usize,
    pub in_channels: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
}

impl<B: Backend> Conv2d<B> {
    /// Loads `{prefix}.weight` (`[out, in, k, k]`) and the optional
    /// `{prefix}.bias`, reordered for [`Backend::conv2d`].
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let shape = loader.shape(&name)?;
        let [out, inputs, kh, kw] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected [out, in, k, k]"
            )));
        };
        if kh != kw || kh == 0 {
            return Err(ModelError::Weights(format!(
                "`{name}`: {kh}x{kw} kernels are not supported"
            )));
        }
        let values = loader.checkpoint.read_f32(&name).await?;
        let cols = inputs * kh * kw;
        let ordered = conv2d_weight_layout(&values, out, inputs, kh);
        drop(values);
        let format = conv_format(loader.stored_format(), cols);
        let host = HostWeight::from_f32(out, cols, &ordered, format).map_err(|e| {
            ModelError::Weights(format!("`{name}` cannot be stored as {format}: {e}"))
        })?;
        drop(ordered);
        Ok(Self {
            weight: loader.backend.upload_weight(host).map_err(backend)?,
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
            out_channels: out,
            in_channels: inputs,
            kernel: kh,
            stride,
            padding,
        })
    }

    /// Loads a stride-1 convolution that keeps the size.
    pub async fn load_same<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
    ) -> Result<Self> {
        let k = loader.shape(&format!("{prefix}.weight"))?.last().copied();
        Self::load(loader, prefix, 1, k.unwrap_or(1) / 2).await
    }

    /// The convolution of `x`.
    pub fn forward(&self, b: &B, x: &Image<B>) -> Result<Image<B>> {
        let p = Conv2dParams {
            height: x.height,
            width: x.width,
            in_channels: self.in_channels,
            kernel: self.kernel,
            stride: self.stride,
            padding: self.padding,
        };
        if !p.is_valid() {
            return Err(ModelError::State(format!(
                "a {}x{} image is too small for {p:?}",
                x.height, x.width
            )));
        }
        let data = b
            .conv2d(&x.data, &self.weight, self.bias.as_ref(), &p)
            .map_err(backend)?;
        Ok(Image {
            data,
            height: p.out_height(),
            width: p.out_width(),
        })
    }
}

/// Group normalization with an affine transform.
pub struct GroupNorm<B: Backend> {
    weight: B::Tensor,
    bias: B::Tensor,
    groups: usize,
    eps: f32,
}

impl<B: Backend> GroupNorm<B> {
    /// Loads `{prefix}.weight` and `{prefix}.bias`.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        groups: usize,
        eps: f64,
    ) -> Result<Self> {
        let weight = loader.vector(&format!("{prefix}.weight")).await?;
        let channels = loader.backend.shape(&weight)[1];
        if groups == 0 || !channels.is_multiple_of(groups) {
            return Err(ModelError::Weights(format!(
                "`{prefix}`: {channels} channels in {groups} groups"
            )));
        }
        Ok(Self {
            weight,
            bias: loader.vector(&format!("{prefix}.bias")).await?,
            groups,
            eps: eps as f32,
        })
    }

    /// The normalized image, followed by a SiLU when `silu` is set.
    pub fn forward(&self, b: &B, x: &Image<B>, silu: bool) -> Result<Image<B>> {
        let y = b
            .group_norm(
                &x.data,
                &self.weight,
                &self.bias,
                self.groups,
                self.eps,
                silu,
            )
            .map_err(backend)?;
        Ok(x.with(y))
    }
}

/// `ResnetBlock2D`: two norm, SiLU and 3x3 convolution stages, the
/// (projected) timestep embedding added in between, and a residual
/// connection (through a 1x1 convolution when the width changes).
pub struct ResnetBlock<B: Backend> {
    norm1: GroupNorm<B>,
    conv1: Conv2d<B>,
    time_emb_proj: Option<Linear<B>>,
    norm2: GroupNorm<B>,
    conv2: Conv2d<B>,
    shortcut: Option<Linear<B>>,
}

impl<B: Backend> ResnetBlock<B> {
    /// Loads the block at `prefix`.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        groups: usize,
        eps: f64,
    ) -> Result<Self> {
        let p = |n: &str| format!("{prefix}.{n}");
        let time_emb_proj = if loader.has(&p("time_emb_proj.weight")) {
            Some(Linear::load(loader, &p("time_emb_proj")).await?)
        } else {
            None
        };
        let shortcut = if loader.has(&p("conv_shortcut.weight")) {
            let shape = loader.shape(&p("conv_shortcut.weight"))?;
            if shape.len() == 4 && (shape[2] != 1 || shape[3] != 1) {
                return Err(ModelError::Weights(format!(
                    "`{prefix}`: {shape:?} shortcut convolutions are not supported"
                )));
            }
            Some(Linear::load_flattened(loader, &p("conv_shortcut")).await?)
        } else {
            None
        };
        Ok(Self {
            norm1: GroupNorm::load(loader, &p("norm1"), groups, eps).await?,
            conv1: Conv2d::load_same(loader, &p("conv1")).await?,
            time_emb_proj,
            norm2: GroupNorm::load(loader, &p("norm2"), groups, eps).await?,
            conv2: Conv2d::load_same(loader, &p("conv2")).await?,
            shortcut,
        })
    }

    /// Output channels.
    pub fn out_channels(&self) -> usize {
        self.conv2.out_channels
    }

    /// The block over `x`; `temb` is `silu(timestep embedding)`, `[1, d]`.
    pub fn forward(&self, b: &B, x: &Image<B>, temb: Option<&B::Tensor>) -> Result<Image<B>> {
        let h = self.norm1.forward(b, x, true)?;
        let mut h = self.conv1.forward(b, &h)?;
        if let (Some(proj), Some(temb)) = (&self.time_emb_proj, temb) {
            let t = proj.forward(b, temb)?;
            h = h.with(b.add(&h.data, &t).map_err(backend)?);
        }
        let h = self.norm2.forward(b, &h, true)?;
        let h = self.conv2.forward(b, &h)?;
        let skip = match &self.shortcut {
            Some(s) => s.forward(b, &x.data)?,
            None => x.data.clone(),
        };
        Ok(h.with(b.add(&skip, &h.data).map_err(backend)?))
    }
}

/// Multi-head attention of diffusers' `Attention`: queries from `x`, keys
/// and values from `x` (self-attention) or from a context (cross-attention),
/// then the output projection.
pub struct Attention<B: Backend> {
    /// Self-attention: the stacked q, k, v projections. Cross-attention:
    /// q alone.
    q: Linear<B>,
    /// Cross-attention: the stacked k, v projections of the context.
    kv: Option<Linear<B>>,
    out: Linear<B>,
    inner: usize,
    heads: usize,
}

impl<B: Backend> Attention<B> {
    /// Loads `{prefix}.to_q`, `to_k`, `to_v` and `to_out.0`. The keys read
    /// the context when their input width differs from the queries' or
    /// `cross` is set.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        heads: usize,
        cross: bool,
    ) -> Result<Self> {
        let p = |n: &str| format!("{prefix}.{n}");
        let q_in = loader.shape(&p("to_q.weight"))?;
        let k_in = loader.shape(&p("to_k.weight"))?;
        let cross = cross || q_in.get(1) != k_in.get(1);
        let (q, kv) = if cross {
            let (kv, _) = Linear::load_stacked(loader, &[p("to_k"), p("to_v")]).await?;
            (Linear::load(loader, &p("to_q")).await?, Some(kv))
        } else {
            let (qkv, _) = Linear::load_stacked(loader, &[p("to_q"), p("to_k"), p("to_v")]).await?;
            (qkv, None)
        };
        let out = Linear::load(loader, &p("to_out.0")).await?;
        let inner = out.in_features();
        if heads == 0 || !inner.is_multiple_of(heads) {
            return Err(ModelError::Weights(format!(
                "`{prefix}`: {heads} heads for a width of {inner}"
            )));
        }
        Ok(Self {
            q,
            kv,
            out,
            inner,
            heads,
        })
    }

    /// Attention over `x` (`[rows, width]`), or of `x` over `context`;
    /// `residual` is added to the output.
    pub fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        context: Option<&B::Tensor>,
        residual: &B::Tensor,
    ) -> Result<B::Tensor> {
        let d = self.inner;
        let (q, k, v) = match (&self.kv, context) {
            (Some(kv), Some(ctx)) => {
                let q = self.q.forward(b, x)?;
                let kv = kv.forward(b, ctx)?;
                let parts = b.split_cols(&kv, &[d, d]).map_err(backend)?;
                (q, parts[0].clone(), parts[1].clone())
            }
            (Some(_), None) => {
                return Err(ModelError::State(
                    "cross-attention without a context".to_owned(),
                ));
            }
            (None, _) => {
                let qkv = self.q.forward(b, x)?;
                let parts = b.split_cols(&qkv, &[d, d, d]).map_err(backend)?;
                (parts[0].clone(), parts[1].clone(), parts[2].clone())
            }
        };
        let head_dim = d / self.heads;
        let params = EncoderAttentionParams {
            num_heads: self.heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window: None,
        };
        let attn = b.encoder_attention(&q, &k, &v, &params).map_err(backend)?;
        self.out.forward_residual(b, &attn, residual, None)
    }
}

/// `BasicTransformerBlock`: self-attention, cross-attention over the text
/// and a GEGLU feed-forward, each after a LayerNorm with a residual.
struct TransformerBlock<B: Backend> {
    norm1: LayerNorm<B>,
    attn1: Attention<B>,
    norm2: LayerNorm<B>,
    attn2: Attention<B>,
    norm3: LayerNorm<B>,
    ff_in: Linear<B>,
    ff_out: Linear<B>,
}

impl<B: Backend> TransformerBlock<B> {
    fn forward(&self, b: &B, x: &B::Tensor, context: &B::Tensor) -> Result<B::Tensor> {
        let n = self.norm1.forward(b, x)?;
        let ctx1 = self.attn1.kv.as_ref().map(|_| context);
        let x = self.attn1.forward(b, &n, ctx1, x)?;
        let n = self.norm2.forward(b, &x)?;
        let x = self.attn2.forward(b, &n, Some(context), &x)?;
        let n = self.norm3.forward(b, &x)?;
        let h = self.ff_in.forward(b, &n)?;
        let half = self.ff_in.out_features() / 2;
        let parts = b.split_cols(&h, &[half, half]).map_err(backend)?;
        let gate = b.gelu(&parts[1], Gelu::Erf).map_err(backend)?;
        let h = b.mul(&parts[0], &gate).map_err(backend)?;
        self.ff_out.forward_residual(b, &h, &x, None)
    }
}

/// `Transformer2DModel` over pixels: group norm, input projection (a 1x1
/// convolution or a linear layer), transformer blocks, output projection
/// and a residual connection.
pub struct SpatialTransformer<B: Backend> {
    norm: GroupNorm<B>,
    proj_in: Linear<B>,
    blocks: Vec<TransformerBlock<B>>,
    proj_out: Linear<B>,
}

impl<B: Backend> SpatialTransformer<B> {
    /// Loads the transformer at `prefix` with `heads` attention heads.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        heads: usize,
        groups: usize,
        only_cross_attention: bool,
    ) -> Result<Self> {
        let p = |n: &str| format!("{prefix}.{n}");
        let mut blocks = Vec::new();
        while loader.has(&p(&format!(
            "transformer_blocks.{}.norm1.weight",
            blocks.len()
        ))) {
            let t = p(&format!("transformer_blocks.{}", blocks.len()));
            let q = |n: &str| format!("{t}.{n}");
            blocks.push(TransformerBlock {
                norm1: LayerNorm::load(loader, &q("norm1"), 1e-5).await?,
                attn1: Attention::load(loader, &q("attn1"), heads, only_cross_attention).await?,
                norm2: LayerNorm::load(loader, &q("norm2"), 1e-5).await?,
                attn2: Attention::load(loader, &q("attn2"), heads, true).await?,
                norm3: LayerNorm::load(loader, &q("norm3"), 1e-5).await?,
                ff_in: Linear::load(loader, &q("ff.net.0.proj")).await?,
                ff_out: Linear::load(loader, &q("ff.net.2")).await?,
            });
        }
        if blocks.is_empty() {
            return Err(ModelError::Weights(format!(
                "`{prefix}`: no transformer block"
            )));
        }
        Ok(Self {
            norm: GroupNorm::load(loader, &p("norm"), groups, 1e-6).await?,
            proj_in: Linear::load_flattened(loader, &p("proj_in")).await?,
            blocks,
            proj_out: Linear::load_flattened(loader, &p("proj_out")).await?,
        })
    }

    /// The transformer over `x` attending to `context` (`[tokens, dim]`).
    pub fn forward(&self, b: &B, x: &Image<B>, context: &B::Tensor) -> Result<Image<B>> {
        let n = self.norm.forward(b, x, false)?;
        let mut h = self.proj_in.forward(b, &n.data)?;
        for block in &self.blocks {
            h = block.forward(b, &h, context)?;
        }
        Ok(x.with(self.proj_out.forward_residual(b, &h, &x.data, None)?))
    }
}
