//! Gemma 2 as a text encoder (`Gemma2Model`, Sana's): the last hidden
//! states of a prompt, after the final norm.
//!
//! A decoder-only model run once over the whole prompt, causally and
//! without a KV cache ([`Backend::sequence_attention`]): embeddings scaled
//! by `√hidden`, then per layer `x + post_norm(attention(norm(x)))` and
//! `x + post_norm(mlp(norm(x)))` with zero-centred RMSNorms (`1 + w`), RoPE,
//! grouped-query attention whose scores are soft-capped (`cap ·
//! tanh(score / cap)`), and a GELU-gated feed-forward. Its matrices take
//! the load format (Q8_0 and Q4_0 included), so the 2.6B-parameter
//! encoder of Sana fits in 1.5 GB at 4 bits.

// After huggingface/transformers (src/transformers/models/gemma2/
// modeling_gemma2.py), licensed under Apache-2.0. See THIRD_PARTY.md.

use serde_json::Value;
use webslm_core::size::clamped;
use webslm_core::{RopeConfig, RopeScaling, WeightSource};
use webslm_ops::{Backend, Gelu, Rope, SequenceAttentionParams};

use super::size_field;
use crate::blocks::{Linear, Loader, RmsNorm};
use crate::error::{ModelError, Result, backend};

/// One decoder layer.
struct GemmaLayer<B: Backend> {
    input_norm: RmsNorm<B>,
    /// Query, key and value projections stacked.
    qkv: Linear<B>,
    o_proj: Linear<B>,
    post_attention_norm: RmsNorm<B>,
    pre_feedforward_norm: RmsNorm<B>,
    /// Gate and up projections stacked.
    gate_up: Linear<B>,
    down: Linear<B>,
    post_feedforward_norm: RmsNorm<B>,
}

/// The Gemma 2 text encoder.
pub struct GemmaTextEncoder<B: Backend> {
    embed_tokens: B::Weight,
    /// `√hidden` in every column, `[1, hidden]`.
    embed_scale: B::Tensor,
    layers: Vec<GemmaLayer<B>>,
    norm: RmsNorm<B>,
    rope: Rope,
    hidden: usize,
    intermediate: usize,
    vocab: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    softcap: Option<f32>,
    /// Longest prompt every layer attends to whole: the sliding window of
    /// the local layers.
    max_tokens: usize,
}

fn config_f64(config: &Value, key: &str) -> Option<f64> {
    config.get(key).and_then(Value::as_f64)
}

impl<B: Backend> GemmaTextEncoder<B> {
    /// Loads `embed_tokens`, `layers.*` and `norm` (the tensor names of
    /// `Gemma2Model`; a `model.` prefix is accepted too). Sizes come from
    /// the weights; `config` gives the head size, RoPE base, norm epsilon,
    /// attention scale (`query_pre_attn_scalar`), soft cap and sliding
    /// window.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, config: &Value) -> Result<Self> {
        let prefix = if loader.has("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        };
        let p = |name: &str| format!("{prefix}{name}");
        let embed_name = p("embed_tokens.weight");
        let shape = loader.shape(&embed_name)?;
        let [vocab, hidden] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{embed_name}` has shape {shape:?}, expected [vocab, hidden]"
            )));
        };
        let eps = config_f64(config, "rms_norm_eps").unwrap_or(1e-6);
        let head_dim = size_field(config, "head_dim")?.unwrap_or(256);
        let theta = config_f64(config, "rope_theta")
            .or_else(|| {
                config
                    .get("rope_parameters")
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(10000.0);
        let query_scalar = config_f64(config, "query_pre_attn_scalar").unwrap_or(head_dim as f64);
        let softcap = config_f64(config, "attn_logit_softcapping")
            .filter(|&c| c > 0.0)
            .map(|c| c as f32);
        let max_tokens = config
            .get("sliding_window")
            .and_then(Value::as_u64)
            .map_or(usize::MAX, clamped);
        if !(query_scalar.is_finite() && query_scalar > 0.0) {
            return Err(ModelError::Weights(format!(
                "Gemma 2: query_pre_attn_scalar = {query_scalar}"
            )));
        }
        let mut layers = Vec::new();
        while loader.has(&p(&format!(
            "layers.{}.input_layernorm.weight",
            layers.len()
        ))) {
            let l = p(&format!("layers.{}", layers.len()));
            let n = |name: &str| format!("{l}.{name}");
            let norm =
                |name: String| async move { RmsNorm::load_with(loader, &name, eps, true).await };
            let (qkv, widths) = Linear::load_stacked(
                loader,
                &[
                    n("self_attn.q_proj"),
                    n("self_attn.k_proj"),
                    n("self_attn.v_proj"),
                ],
            )
            .await?;
            let (gate_up, mlp_widths) =
                Linear::load_stacked(loader, &[n("mlp.gate_proj"), n("mlp.up_proj")]).await?;
            let layer = GemmaLayer {
                input_norm: norm(n("input_layernorm.weight")).await?,
                qkv,
                o_proj: Linear::load(loader, &n("self_attn.o_proj")).await?,
                post_attention_norm: norm(n("post_attention_layernorm.weight")).await?,
                pre_feedforward_norm: norm(n("pre_feedforward_layernorm.weight")).await?,
                gate_up,
                down: Linear::load(loader, &n("mlp.down_proj")).await?,
                post_feedforward_norm: norm(n("post_feedforward_layernorm.weight")).await?,
            };
            if layers.is_empty() {
                // The first layer fixes the sizes; the others must agree.
                Self::check_widths(&l, &widths, &mlp_widths, hidden, head_dim)?;
            }
            layers.push((layer, widths, mlp_widths));
        }
        if layers.is_empty() {
            return Err(ModelError::Weights("no Gemma 2 layer".to_owned()));
        }
        let (q, kv) = (layers[0].1[0], layers[0].1[1]);
        let intermediate = layers[0].2[0];
        if layers
            .iter()
            .any(|(_, w, m)| w[..] != layers[0].1[..] || m[..] != layers[0].2[..])
        {
            return Err(ModelError::Weights(
                "Gemma 2 layers of different sizes".to_owned(),
            ));
        }
        let inv_freq = RopeConfig {
            theta,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
            mrope_section: None,
            mrope_interleaved: false,
        }
        .inv_freq(head_dim);
        let embed_scale = loader
            .backend
            .tensor(&vec![(hidden as f32).sqrt(); hidden], [1, hidden])
            .map_err(backend)?;
        Ok(Self {
            embed_tokens: loader.weight(&embed_name).await?,
            embed_scale,
            layers: layers.into_iter().map(|(l, _, _)| l).collect(),
            norm: RmsNorm::load_with(loader, &p("norm.weight"), eps, true).await?,
            rope: Rope::new(head_dim, inv_freq),
            hidden,
            intermediate,
            vocab,
            heads: q / head_dim,
            kv_heads: kv / head_dim,
            head_dim,
            scale: (1.0 / query_scalar.sqrt()) as f32,
            softcap,
            max_tokens,
        })
    }

    fn check_widths(
        layer: &str,
        widths: &[usize],
        mlp_widths: &[usize],
        hidden: usize,
        head_dim: usize,
    ) -> Result<()> {
        let [q, k, v] = widths[..] else {
            return Err(ModelError::Weights(format!("{layer}: expected q, k and v")));
        };
        let heads_ok = head_dim > 0
            && head_dim.is_multiple_of(2)
            && q.is_multiple_of(head_dim)
            && k.is_multiple_of(head_dim)
            && k == v
            && k > 0
            && (q / head_dim).is_multiple_of(k / head_dim);
        if !heads_ok {
            return Err(ModelError::Weights(format!(
                "{layer}: q {q}, k {k}, v {v} for heads of {head_dim}"
            )));
        }
        if mlp_widths.len() != 2 || mlp_widths[0] != mlp_widths[1] || hidden == 0 {
            return Err(ModelError::Weights(format!(
                "{layer}: gate and up widths {mlp_widths:?}"
            )));
        }
        Ok(())
    }

    /// Hidden size (the width of the output).
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The last hidden states of `ids` (`[ids.len(), hidden]`), after the
    /// final norm.
    pub fn forward(&self, b: &B, ids: &[u32]) -> Result<B::Tensor> {
        let n = ids.len();
        if n == 0 {
            return Err(ModelError::State("an empty prompt".to_owned()));
        }
        if n > self.max_tokens {
            return Err(ModelError::State(format!(
                "{n} tokens exceed the text encoder's window of {}",
                self.max_tokens
            )));
        }
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= self.vocab) {
            return Err(ModelError::State(format!(
                "token {id} is outside the vocabulary of {}",
                self.vocab
            )));
        }
        let embedded = b.embedding(&self.embed_tokens, ids).map_err(backend)?;
        let mut x = b.mul(&embedded, &self.embed_scale).map_err(backend)?;
        let positions: Vec<u32> = (0..n as u32).collect();
        let (q_width, kv_width) = (self.heads * self.head_dim, self.kv_heads * self.head_dim);
        let params = SequenceAttentionParams {
            num_heads: self.heads,
            num_kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            causal: true,
            softcap: self.softcap,
        };
        for layer in &self.layers {
            let qkv = layer.qkv.forward_normed(b, &x, &layer.input_norm)?;
            let parts = b
                .split_cols(&qkv, &[q_width, kv_width, kv_width])
                .map_err(backend)?;
            let q = b.rope(&parts[0], &positions, &self.rope).map_err(backend)?;
            let k = b.rope(&parts[1], &positions, &self.rope).map_err(backend)?;
            let attn = b
                .sequence_attention(&q, &k, &parts[2], &params)
                .map_err(backend)?;
            x = layer
                .o_proj
                .forward_residual(b, &attn, &x, Some(&layer.post_attention_norm))?;
            let gate_up = layer
                .gate_up
                .forward_normed(b, &x, &layer.pre_feedforward_norm)?;
            let parts = b
                .split_cols(&gate_up, &[self.intermediate, self.intermediate])
                .map_err(backend)?;
            let gate = b.gelu(&parts[0], Gelu::Tanh).map_err(backend)?;
            let h = b.mul(&gate, &parts[1]).map_err(backend)?;
            x = layer
                .down
                .forward_residual(b, &h, &x, Some(&layer.post_feedforward_norm))?;
        }
        self.norm.forward(b, &x)
    }
}
