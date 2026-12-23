//! The CLIP text encoder of Stable Diffusion pipelines (`CLIPTextModel`):
//! token and learned position embeddings, pre-norm transformer layers with
//! causal attention and a `quick_gelu` (or GELU) MLP, and a final
//! LayerNorm. The pipeline conditions the UNet on every token's last
//! hidden state.

// After huggingface/transformers (models/clip/modeling_clip.py), Apache-2.0,
// and huggingface/candle (candle-transformers/src/models/stable_diffusion/
// clip.rs), MIT OR Apache-2.0. See THIRD_PARTY.md.

use serde_json::Value;
use webslm_core::WeightSource;
use webslm_ops::{AttentionParams, Backend, Gelu};

use super::size_field;
use crate::blocks::{LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// The MLP activation.
enum Activation<B: Backend> {
    /// `x · sigmoid(1.702 x)`, with a `[1, intermediate]` row of 1.702.
    QuickGelu(B::Tensor),
    Gelu(Gelu),
}

struct Layer<B: Backend> {
    norm1: LayerNorm<B>,
    qkv: Linear<B>,
    out: Linear<B>,
    norm2: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

/// A CLIP text encoder.
pub struct ClipTextEncoder<B: Backend> {
    token_embedding: B::Weight,
    positions: B::Tensor,
    layers: Vec<Layer<B>>,
    final_norm: LayerNorm<B>,
    hidden: usize,
    heads: usize,
    activation: Activation<B>,
}

impl<B: Backend> ClipTextEncoder<B> {
    /// Loads `text_model.*` (or the same names without the prefix) with the settings of `config` (the text
    /// encoder's `config.json`).
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        let b = loader.backend;
        let heads = size_field(config, "num_attention_heads")?.unwrap_or(12);
        let eps = config
            .get("layer_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5);
        let act = config
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("quick_gelu");
        let gelu = match act {
            "quick_gelu" => None,
            other => Some(Gelu::from_hidden_act(other).ok_or_else(|| {
                ModelError::Weights(format!("text encoder activation `{other}`"))
            })?),
        };
        // `text_model.*` in checkpoints; without the prefix in
        // `transformers` 5's own state dicts.
        let prefix = if loader.has("text_model.embeddings.token_embedding.weight") {
            "text_model."
        } else {
            ""
        };
        let token_embedding = loader
            .weight(&format!("{prefix}embeddings.token_embedding.weight"))
            .await?;
        let pos_name = format!("{prefix}embeddings.position_embedding.weight");
        let pos_shape = loader.shape(&pos_name)?;
        let [max_positions, hidden] = pos_shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{pos_name}` has shape {pos_shape:?}"
            )));
        };
        let positions = loader.tensor(&pos_name, max_positions, hidden).await?;
        let mut layers = Vec::new();
        loop {
            let p = format!("{prefix}encoder.layers.{}", layers.len());
            if !loader.has(&format!("{p}.layer_norm1.weight")) {
                break;
            }
            let n = |name: &str| format!("{p}.{name}");
            let (qkv, _) = Linear::load_stacked(
                loader,
                &[
                    n("self_attn.q_proj"),
                    n("self_attn.k_proj"),
                    n("self_attn.v_proj"),
                ],
            )
            .await?;
            layers.push(Layer {
                norm1: LayerNorm::load(loader, &n("layer_norm1"), eps).await?,
                qkv,
                out: Linear::load(loader, &n("self_attn.out_proj")).await?,
                norm2: LayerNorm::load(loader, &n("layer_norm2"), eps).await?,
                fc1: Linear::load(loader, &n("mlp.fc1")).await?,
                fc2: Linear::load(loader, &n("mlp.fc2")).await?,
            });
        }
        let Some(first) = layers.first() else {
            return Err(ModelError::Weights(
                "text encoder without layers".to_owned(),
            ));
        };
        if heads == 0
            || hidden == 0
            || !hidden.is_multiple_of(heads)
            || first.qkv.out_features() != 3 * hidden
        {
            return Err(ModelError::Weights(format!(
                "text encoder: {heads} heads for a width of {hidden}"
            )));
        }
        let activation = match gelu {
            Some(kind) => Activation::Gelu(kind),
            None => {
                let width = first.fc1.out_features();
                Activation::QuickGelu(b.tensor(&vec![1.702; width], [1, width]).map_err(backend)?)
            }
        };
        Ok(Self {
            token_embedding,
            positions,
            layers,
            final_norm: LayerNorm::load(loader, &format!("{prefix}final_layer_norm"), eps).await?,
            hidden,
            heads,
            activation,
        })
    }

    /// Width of the hidden states.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The last hidden states of `ids` (`[ids.len(), hidden]`).
    pub fn forward(&self, b: &B, ids: &[u32]) -> Result<B::Tensor> {
        let n = ids.len();
        let max = b.shape(&self.positions)[0];
        if n == 0 || n > max {
            return Err(ModelError::State(format!(
                "{n} prompt tokens for a text encoder of {max} positions"
            )));
        }
        let tokens = b.embedding(&self.token_embedding, ids).map_err(backend)?;
        let positions = b.slice_rows(&self.positions, 0, n).map_err(backend)?;
        let mut x = b.add(&tokens, &positions).map_err(backend)?;
        let head_dim = self.hidden / self.heads;
        let params = AttentionParams {
            num_heads: self.heads,
            num_kv_heads: self.heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            start_pos: 0,
            sliding_window: None,
        };
        for layer in &self.layers {
            let normed = layer.norm1.forward(b, &x)?;
            let qkv = layer.qkv.forward(b, &normed)?;
            let parts = b.split_cols(&qkv, &[self.hidden; 3]).map_err(backend)?;
            // Causal attention through a fresh KV cache of the prompt.
            let mut cache = b.kv_cache(self.heads, head_dim, n).map_err(backend)?;
            b.kv_append(&mut cache, &parts[1], &parts[2])
                .map_err(backend)?;
            let attn = b.attention(&parts[0], &cache, &params).map_err(backend)?;
            x = layer.out.forward_residual(b, &attn, &x, None)?;
            let normed = layer.norm2.forward(b, &x)?;
            let h = layer.fc1.forward(b, &normed)?;
            let h = match &self.activation {
                Activation::QuickGelu(scale) => {
                    let gate = b.mul(&h, scale).map_err(backend)?;
                    b.sigmoid_mul(&h, &gate).map_err(backend)?
                }
                Activation::Gelu(kind) => b.gelu(&h, *kind).map_err(backend)?,
            };
            x = layer.fc2.forward_residual(b, &h, &x, None)?;
        }
        self.final_norm.forward(b, &x)
    }
}
