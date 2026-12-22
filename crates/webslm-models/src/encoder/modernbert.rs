//! ModernBERT encoders (`model_type: "modernbert"`: ModernBERT, Ettin,
//! mmBERT): token embeddings and a LayerNorm, then pre-norm layers (the
//! first without its attention norm) of bidirectional attention rotated by
//! RoPE and a GeGLU MLP, and a final LayerNorm. Layers alternate between
//! global attention and local attention over a band of
//! `local_attention / 2` tokens on each side, each kind with its own RoPE
//! base. No projection has a bias; LayerNorms have none either unless
//! `norm_bias` says so.

use webslm_core::config::MAX_LAYERS;
use webslm_core::size::clamped;
use webslm_core::{ModelConfig, RopeConfig, RopeScaling, WeightFormat, WeightSource};
use webslm_ops::{Backend, EncoderAttentionParams, Gelu, Rope};

use super::{config_usize, segment_attention, segment_positions};
use crate::blocks::{LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

struct ModernBertLayer<B: Backend> {
    /// `None` for the first layer (an identity in `transformers`).
    attention_norm: Option<LayerNorm<B>>,
    qkv: Linear<B>,
    out: Linear<B>,
    mlp_norm: LayerNorm<B>,
    /// Input and gate of the GeGLU, stacked.
    wi: Linear<B>,
    wo: Linear<B>,
    /// Local (banded) attention, else global.
    local: bool,
}

/// A loaded ModernBERT encoder.
pub(crate) struct ModernBert<B: Backend> {
    embeddings: B::Weight,
    embedding_norm: LayerNorm<B>,
    layers: Vec<ModernBertLayer<B>>,
    final_norm: LayerNorm<B>,
    hidden: usize,
    heads: usize,
    intermediate: usize,
    gelu: Gelu,
    global_rope: Rope,
    local_rope: Rope,
    /// Tokens seen on each side by local layers.
    window: usize,
    max_positions: usize,
}

/// The RoPE base of `kind` (`"full_attention"` or `"sliding_attention"`):
/// `rope_parameters` (`transformers` 5), else `global_rope_theta` or
/// `local_rope_theta`, else ModernBERT's defaults.
fn rope_theta(config: &ModelConfig, kind: &str) -> f64 {
    let (legacy, default) = match kind {
        "full_attention" => ("global_rope_theta", 160_000.0),
        _ => ("local_rope_theta", 10_000.0),
    };
    config
        .get("rope_parameters")
        .and_then(|p| p.get(kind))
        .and_then(|p| p.get("rope_theta"))
        .and_then(serde_json::Value::as_f64)
        .or_else(|| config.get(legacy).and_then(serde_json::Value::as_f64))
        .unwrap_or(default)
}

/// Whether each of `layers` layers attends locally: `layer_types` when
/// given, else every layer but one in `global_attn_every_n_layers`.
fn local_layers(config: &ModelConfig, layers: usize) -> Result<Vec<bool>> {
    if let Some(types) = config
        .get("layer_types")
        .and_then(serde_json::Value::as_array)
    {
        if types.len() != layers {
            return Err(ModelError::Weights(format!(
                "{} layer types for {layers} layers",
                types.len()
            )));
        }
        return types
            .iter()
            .map(|t| match t.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => Err(ModelError::UnsupportedArchitecture(format!(
                    "modernbert layer type {other:?}"
                ))),
            })
            .collect();
    }
    let every = config
        .get("global_attn_every_n_layers")
        .and_then(serde_json::Value::as_u64)
        .map_or(3, clamped)
        .max(1);
    Ok((0..layers).map(|i| !i.is_multiple_of(every)).collect())
}

impl<B: Backend> ModernBert<B> {
    pub(crate) async fn load<S: WeightSource>(
        config: &ModelConfig,
        loader: &Loader<'_, S, B>,
        embedding_format: WeightFormat,
    ) -> Result<Self> {
        let p = ["", "model.", "encoder.", "encoder.model."]
            .into_iter()
            .find(|p| loader.has(&format!("{p}embeddings.norm.weight")))
            .unwrap_or_default();
        let eps = config
            .get("norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-5);
        let act = config
            .get("hidden_activation")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("gelu");
        let gelu = Gelu::from_hidden_act(act).ok_or_else(|| {
            ModelError::UnsupportedArchitecture(format!("modernbert with `{act}`"))
        })?;
        let heads = config_usize(config, "num_attention_heads")?;
        let num_layers = config_usize(config, "num_hidden_layers")?;
        if num_layers > MAX_LAYERS {
            return Err(ModelError::Weights(format!(
                "num_hidden_layers = {num_layers} (at most {MAX_LAYERS} are supported)"
            )));
        }
        let local = local_layers(config, num_layers)?;
        // `local_attention` is the whole band (`sliding_window`, half of it,
        // in configs saved by `transformers` 5).
        let window = match config
            .get("local_attention")
            .and_then(serde_json::Value::as_u64)
        {
            Some(band) => clamped(band / 2),
            None => config
                .get("sliding_window")
                .and_then(serde_json::Value::as_u64)
                .map_or(64, clamped),
        };
        let max_positions = config
            .get("max_position_embeddings")
            .and_then(serde_json::Value::as_u64)
            .map_or(8192, clamped);

        // Masked-LM checkpoints tie the token embeddings to the decoder,
        // and some keep the shared matrix only as `decoder.weight` (the
        // safetensors conversions of Ettin and mmBERT).
        let tok_name = format!("{p}embeddings.tok_embeddings.weight");
        let embeddings_name = if !loader.has(&tok_name) && loader.has("decoder.weight") {
            "decoder.weight"
        } else {
            &tok_name
        };
        let embeddings = loader
            .with_format(embedding_format)
            .weight(embeddings_name)
            .await?;
        let hidden = loader.backend.weight_shape(&embeddings)[1];
        let embedding_norm = LayerNorm::load(loader, &format!("{p}embeddings.norm"), eps).await?;
        let mut layers = Vec::with_capacity(num_layers);
        for (i, local) in local.into_iter().enumerate() {
            let l = format!("{p}layers.{i}");
            let attention_norm = if loader.has(&format!("{l}.attn_norm.weight")) {
                Some(LayerNorm::load(loader, &format!("{l}.attn_norm"), eps).await?)
            } else if i == 0 {
                None
            } else {
                return Err(ModelError::Weights(format!("no `{l}.attn_norm.weight`")));
            };
            layers.push(ModernBertLayer {
                attention_norm,
                qkv: Linear::load(loader, &format!("{l}.attn.Wqkv")).await?,
                out: Linear::load(loader, &format!("{l}.attn.Wo")).await?,
                mlp_norm: LayerNorm::load(loader, &format!("{l}.mlp_norm"), eps).await?,
                wi: Linear::load(loader, &format!("{l}.mlp.Wi")).await?,
                wo: Linear::load(loader, &format!("{l}.mlp.Wo")).await?,
                local,
            });
        }
        let final_norm = LayerNorm::load(loader, &format!("{p}final_norm"), eps).await?;
        let Some(first) = layers.first() else {
            return Err(ModelError::Weights("no ModernBERT layer".to_owned()));
        };
        if heads == 0
            || hidden == 0
            || !hidden.is_multiple_of(heads)
            || first.qkv.out_features() != 3 * hidden
        {
            return Err(ModelError::Weights(format!(
                "{heads} heads for a width of {hidden} (Wqkv yields {})",
                first.qkv.out_features()
            )));
        }
        let intermediate = first.wo.in_features();
        if first.wi.out_features() != 2 * intermediate {
            return Err(ModelError::Weights(format!(
                "Wi yields {} values for a GeGLU of {intermediate}",
                first.wi.out_features()
            )));
        }
        let head_dim = hidden / heads;
        let rope = |theta: f64| {
            let config = RopeConfig {
                theta,
                partial_rotary_factor: 1.0,
                scaling: RopeScaling::None,
                mrope_section: None,
                mrope_interleaved: false,
            };
            Rope::new(head_dim, config.inv_freq(head_dim))
        };
        Ok(Self {
            embeddings,
            embedding_norm,
            layers,
            final_norm,
            hidden,
            heads,
            intermediate,
            gelu,
            global_rope: rope(rope_theta(config, "full_attention")),
            local_rope: rope(rope_theta(config, "sliding_attention")),
            window,
            max_positions,
        })
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.hidden
    }

    pub(crate) fn max_positions(&self) -> usize {
        self.max_positions
    }

    pub(crate) fn linears(&self) -> Vec<&Linear<B>> {
        self.layers
            .iter()
            .flat_map(|l| [&l.qkv, &l.out, &l.wi, &l.wo])
            .collect()
    }

    /// The last hidden states of the sequences of `ids` laid end to end
    /// (`segments` gives their lengths).
    pub(crate) fn forward(&self, b: &B, ids: &[u32], segments: &[usize]) -> Result<B::Tensor> {
        let embedded = b.embedding(&self.embeddings, ids).map_err(backend)?;
        let mut x = self.embedding_norm.forward(b, &embedded)?;
        let positions = segment_positions(segments);
        let head_dim = self.hidden / self.heads;
        let global = EncoderAttentionParams {
            num_heads: self.heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window: None,
        };
        let local = EncoderAttentionParams {
            window: Some(self.window),
            ..global
        };
        for layer in &self.layers {
            let normed = match &layer.attention_norm {
                Some(norm) => norm.forward(b, &x)?,
                None => x.clone(),
            };
            let qkv = layer.qkv.forward(b, &normed)?;
            let parts = b.split_cols(&qkv, &[self.hidden; 3]).map_err(backend)?;
            let (rope, params) = if layer.local {
                (&self.local_rope, &local)
            } else {
                (&self.global_rope, &global)
            };
            let q = b.rope(&parts[0], &positions, rope).map_err(backend)?;
            let k = b.rope(&parts[1], &positions, rope).map_err(backend)?;
            let attn = segment_attention(b, &q, &k, &parts[2], segments, params)?;
            x = layer.out.forward_residual(b, &attn, &x, None)?;
            let normed = layer.mlp_norm.forward(b, &x)?;
            let wi = layer.wi.forward(b, &normed)?;
            let halves = b
                .split_cols(&wi, &[self.intermediate; 2])
                .map_err(backend)?;
            let act = b.gelu(&halves[0], self.gelu).map_err(backend)?;
            let glu = b.mul(&act, &halves[1]).map_err(backend)?;
            x = layer.wo.forward_residual(b, &glu, &x, None)?;
        }
        self.final_norm.forward(b, &x)
    }
}
