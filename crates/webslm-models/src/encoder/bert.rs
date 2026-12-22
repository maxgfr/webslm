//! BERT encoders (`model_type: "bert"`: BERT, MiniLM, BGE, E5...): word,
//! absolute position and token type embeddings summed and normalized, then
//! post-norm layers of bidirectional multi-head attention and a GELU MLP,
//! every projection with a bias, every LayerNorm with a bias.

// Adapted from huggingface/candle (candle-transformers/src/models/bert.rs),
// licensed under MIT OR Apache-2.0. See THIRD_PARTY.md.

use webslm_core::{ModelConfig, WeightFormat, WeightSource};
use webslm_ops::{Backend, EncoderAttentionParams, Gelu};

use super::{config_usize, segment_attention, segment_positions};
use crate::blocks::{LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

struct BertLayer<B: Backend> {
    /// Query, key and value stacked.
    qkv: Linear<B>,
    out: Linear<B>,
    attention_norm: LayerNorm<B>,
    up: Linear<B>,
    down: Linear<B>,
    output_norm: LayerNorm<B>,
}

/// A loaded BERT encoder.
pub(crate) struct Bert<B: Backend> {
    word: B::Weight,
    position: B::Weight,
    /// Row 0 of the token type table, added to every token (one segment).
    token_type: Option<B::Tensor>,
    embedding_norm: LayerNorm<B>,
    layers: Vec<BertLayer<B>>,
    hidden: usize,
    heads: usize,
    gelu: Gelu,
    max_positions: usize,
}

impl<B: Backend> Bert<B> {
    pub(crate) async fn load<S: WeightSource>(
        config: &ModelConfig,
        loader: &Loader<'_, S, B>,
        embedding_format: WeightFormat,
    ) -> Result<Self> {
        let p = if loader.has("bert.embeddings.word_embeddings.weight") {
            "bert."
        } else {
            ""
        };
        let eps = config
            .get("layer_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-12);
        let act = config
            .get("hidden_act")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("gelu");
        let gelu = Gelu::from_hidden_act(act)
            .ok_or_else(|| ModelError::UnsupportedArchitecture(format!("bert with `{act}`")))?;
        if let Some(kind) = config
            .get("position_embedding_type")
            .and_then(serde_json::Value::as_str)
            .filter(|k| *k != "absolute")
        {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "bert with `{kind}` position embeddings"
            )));
        }
        let heads = config_usize(config, "num_attention_heads")?;

        let word_name = format!("{p}embeddings.word_embeddings.weight");
        let position_name = format!("{p}embeddings.position_embeddings.weight");
        let word = loader
            .with_format(embedding_format)
            .weight(&word_name)
            .await?;
        let position = loader
            .with_format(WeightFormat::F32)
            .weight(&position_name)
            .await?;
        let b = loader.backend;
        let [max_positions, hidden] = b.weight_shape(&position);
        if hidden == 0 {
            return Err(ModelError::Weights(format!("`{position_name}` is empty")));
        }
        let type_name = format!("{p}embeddings.token_type_embeddings.weight");
        let token_type = if loader.has(&type_name) {
            let table = loader.checkpoint.read_f32(&type_name).await?;
            if table.len() < hidden || table.len() % hidden != 0 {
                return Err(ModelError::Weights(format!(
                    "`{type_name}` has {} values for a width of {hidden}",
                    table.len()
                )));
            }
            Some(b.tensor(&table[..hidden], [1, hidden]).map_err(backend)?)
        } else {
            None
        };
        let embedding_norm =
            LayerNorm::load(loader, &format!("{p}embeddings.LayerNorm"), eps).await?;

        let mut layers = Vec::new();
        loop {
            let l = format!("{p}encoder.layer.{}", layers.len());
            if !loader.has(&format!("{l}.attention.self.query.weight")) {
                break;
            }
            let attention = format!("{l}.attention");
            let qkv_names = ["query", "key", "value"].map(|n| format!("{attention}.self.{n}"));
            layers.push(BertLayer {
                qkv: Linear::load_stacked(loader, &qkv_names).await?.0,
                out: Linear::load(loader, &format!("{attention}.output.dense")).await?,
                attention_norm: LayerNorm::load(
                    loader,
                    &format!("{attention}.output.LayerNorm"),
                    eps,
                )
                .await?,
                up: Linear::load(loader, &format!("{l}.intermediate.dense")).await?,
                down: Linear::load(loader, &format!("{l}.output.dense")).await?,
                output_norm: LayerNorm::load(loader, &format!("{l}.output.LayerNorm"), eps).await?,
            });
        }
        let expected = config_usize(config, "num_hidden_layers")?;
        if layers.len() != expected {
            return Err(ModelError::Weights(format!(
                "{} BERT layers in the checkpoint, config.json says {expected}",
                layers.len()
            )));
        }
        let Some(first) = layers.first() else {
            return Err(ModelError::Weights("no BERT layer".to_owned()));
        };
        if heads == 0 || !hidden.is_multiple_of(heads) || first.qkv.out_features() != 3 * hidden {
            return Err(ModelError::Weights(format!(
                "{heads} heads for a width of {hidden}"
            )));
        }
        Ok(Self {
            word,
            position,
            token_type,
            embedding_norm,
            layers,
            hidden,
            heads,
            gelu,
            max_positions,
        })
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// Positions of the absolute position table.
    pub(crate) fn max_positions(&self) -> usize {
        self.max_positions
    }

    pub(crate) fn linears(&self) -> Vec<&Linear<B>> {
        self.layers
            .iter()
            .flat_map(|l| [&l.qkv, &l.out, &l.up, &l.down])
            .collect()
    }

    /// The last hidden states of the sequences of `ids` laid end to end
    /// (`segments` gives their lengths).
    pub(crate) fn forward(&self, b: &B, ids: &[u32], segments: &[usize]) -> Result<B::Tensor> {
        if let Some(&len) = segments.iter().find(|&&len| len > self.max_positions) {
            return Err(ModelError::State(format!(
                "a sequence of {len} tokens, above the {} positions of the model",
                self.max_positions
            )));
        }
        let mut x = b.embedding(&self.word, ids).map_err(backend)?;
        if let Some(token_type) = &self.token_type {
            x = b.add(&x, token_type).map_err(backend)?;
        }
        let positions = b
            .embedding(&self.position, &segment_positions(segments))
            .map_err(backend)?;
        x = b.add(&x, &positions).map_err(backend)?;
        x = self.embedding_norm.forward(b, &x)?;
        let head_dim = self.hidden / self.heads;
        let params = EncoderAttentionParams {
            num_heads: self.heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window: None,
        };
        for layer in &self.layers {
            let qkv = layer.qkv.forward(b, &x)?;
            let parts = b.split_cols(&qkv, &[self.hidden; 3]).map_err(backend)?;
            let attn = segment_attention(b, &parts[0], &parts[1], &parts[2], segments, &params)?;
            let h = layer.out.forward_residual(b, &attn, &x, None)?;
            x = layer.attention_norm.forward(b, &h)?;
            let up = layer.up.forward(b, &x)?;
            let act = b.gelu(&up, self.gelu).map_err(backend)?;
            let h = layer.down.forward_residual(b, &act, &x, None)?;
            x = layer.output_norm.forward(b, &h)?;
        }
        Ok(x)
    }
}
