//! Custom architectures: decoder families registered at run time.
//!
//! webslm builds every decoder from the same [`blocks`](crate::blocks)
//! (attention, short convolution, Gated DeltaNet, SwiGLU MLP, RMSNorm), and
//! what tells one family from another is mostly where its weights are and
//! a few conventions. A [`DecoderLayout`] says that: tensor names (with
//! `{i}` for the layer index), which norms exist, how norms and RoPE are
//! applied. A [`ModelFamily`] maps a `model_type` (the `config.json` field,
//! or `general.architecture` of a GGUF file) to a layout and to the typed
//! hyperparameters ([`TextConfig`]). Once registered with
//! [`register_family`], every loader of webslm runs it:
//! [`TextModel::load`](crate::TextModel::load), [`LanguageModel`](crate::LanguageModel),
//! the memory estimate, the CLI and the server (in the same process), on
//! the CPU and the GPU, in every weight format, with LoRA adapters, KV-cache
//! reuse and every generation control.
//!
//! ```
//! use std::borrow::Cow;
//! use webslm_core::{ModelConfig, TextConfig};
//! use webslm_models::family::{register_family, DecoderLayout, ModelFamily};
//! use webslm_models::blocks::AttentionNames;
//!
//! /// A llama-style decoder whose GGUF file uses its own tensor names.
//! struct Tiny;
//!
//! impl ModelFamily for Tiny {
//!     fn model_types(&self) -> &[&str] {
//!         &["tiny"]
//!     }
//!
//!     fn layout(&self, _config: &ModelConfig, _has: &dyn Fn(&str) -> bool) -> webslm_models::Result<DecoderLayout> {
//!         Ok(DecoderLayout {
//!             embed_tokens: Cow::Borrowed("tok_emb.weight"),
//!             layers: Cow::Borrowed("blk.{i}"),
//!             final_norm: Cow::Borrowed("out_norm.weight"),
//!             mixer_norm: Cow::Borrowed("attn_norm"),
//!             mlp_norm: Cow::Borrowed("mlp_norm"),
//!             attention: AttentionNames {
//!                 q: Cow::Borrowed("attn.q"),
//!                 k: Cow::Borrowed("attn.k"),
//!                 v: Cow::Borrowed("attn.v"),
//!                 o: Cow::Borrowed("attn.o"),
//!                 ..AttentionNames::llama()
//!             },
//!             mlp: [Cow::Borrowed("mlp.gate"), Cow::Borrowed("mlp.up"), Cow::Borrowed("mlp.down")],
//!             ..DecoderLayout::llama("model")
//!         })
//!     }
//! }
//!
//! register_family(Tiny);
//! assert!(webslm_models::family::registered_model_types().contains(&"tiny".to_owned()));
//! ```
//!
//! Architectures that are not decoders of these blocks (another head, a
//! memory module, an encoder) are written with the blocks directly: they
//! are public, load from a [`Checkpoint`](webslm_core::checkpoint::Checkpoint)
//! through a [`Loader`](crate::blocks::Loader) and run on any
//! [`Backend`](webslm_ops::Backend). See `examples/custom-architecture`.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock, RwLock};

use webslm_core::{ModelConfig, TextConfig};

use crate::blocks::AttentionNames;
use crate::error::Result;

/// Weight names and conventions of a decoder built from webslm's blocks.
///
/// Layer tensors are `{layers}.{module}.weight` with `{i}` in `layers`
/// replaced by the layer index; which mixer a layer has comes from
/// [`TextConfig::layer_types`] (attention, short convolution or Gated
/// DeltaNet).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderLayout {
    /// The embedding matrix, e.g. `model.embed_tokens.weight`.
    pub embed_tokens: Cow<'static, str>,
    /// Prefix of layer `{i}`, e.g. `model.layers.{i}`.
    pub layers: Cow<'static, str>,
    /// The final norm's weight, e.g. `model.norm.weight`.
    pub final_norm: Cow<'static, str>,
    /// The output projection's module (`lm_head` reads `lm_head.weight`);
    /// tied to the embeddings when the checkpoint lacks it or the config
    /// says `tie_word_embeddings`.
    pub lm_head: Cow<'static, str>,
    /// Norm before the mixer, relative to the layer.
    pub mixer_norm: Cow<'static, str>,
    /// Norm before the MLP, relative to the layer.
    pub mlp_norm: Cow<'static, str>,
    /// Norms of the mixer and MLP outputs (LFM3's sandwich norms), used
    /// when the checkpoint has them.
    pub post_norms: Option<(Cow<'static, str>, Cow<'static, str>)>,
    /// Attention projections and norms, relative to the layer.
    pub attention: AttentionNames,
    /// Short-convolution block (`{conv}.in_proj`, `{conv}.conv`,
    /// `{conv}.out_proj`), relative to the layer.
    pub conv: Cow<'static, str>,
    /// Gated DeltaNet block, relative to the layer.
    pub linear_attention: Cow<'static, str>,
    /// Gate, up and down projections of the SwiGLU MLP, relative to the
    /// layer.
    pub mlp: [Cow<'static, str>; 3],
    /// Norms are stored as `w` and applied as `1 + w` (Qwen3.5).
    pub unit_offset_norms: bool,
    /// LFM3's partial rotary layout.
    pub zero_tail_rope: bool,
    /// Query projections may carry an output gate per value (Qwen3.5).
    pub gated_query: bool,
}

impl DecoderLayout {
    /// Llama, Mistral, Qwen2 and Qwen3 names under `prefix` (`model`).
    pub fn llama(prefix: &str) -> Self {
        Self {
            embed_tokens: format!("{prefix}.embed_tokens.weight").into(),
            layers: format!("{prefix}.layers.{{i}}").into(),
            final_norm: format!("{prefix}.norm.weight").into(),
            lm_head: Cow::Borrowed("lm_head"),
            mixer_norm: Cow::Borrowed("input_layernorm"),
            mlp_norm: Cow::Borrowed("post_attention_layernorm"),
            post_norms: None,
            attention: AttentionNames::llama(),
            conv: Cow::Borrowed("conv"),
            linear_attention: Cow::Borrowed("linear_attn"),
            mlp: [
                Cow::Borrowed("mlp.gate_proj"),
                Cow::Borrowed("mlp.up_proj"),
                Cow::Borrowed("mlp.down_proj"),
            ],
            unit_offset_norms: false,
            zero_tail_rope: false,
            gated_query: false,
        }
    }

    /// LFM2 / LFM2.5 names under `prefix`.
    pub fn lfm2(prefix: &str) -> Self {
        Self {
            final_norm: format!("{prefix}.embedding_norm.weight").into(),
            mixer_norm: Cow::Borrowed("operator_norm"),
            mlp_norm: Cow::Borrowed("ffn_norm"),
            attention: AttentionNames {
                o: Cow::Borrowed("self_attn.out_proj"),
                q_norm: Cow::Borrowed("self_attn.q_layernorm"),
                k_norm: Cow::Borrowed("self_attn.k_layernorm"),
                ..AttentionNames::llama()
            },
            mlp: [
                Cow::Borrowed("feed_forward.w1"),
                Cow::Borrowed("feed_forward.w3"),
                Cow::Borrowed("feed_forward.w2"),
            ],
            ..Self::llama(prefix)
        }
    }

    /// LFM3 names under `prefix`.
    pub fn lfm3(prefix: &str) -> Self {
        Self {
            post_norms: Some((
                Cow::Borrowed("post_operator_norm"),
                Cow::Borrowed("post_ffn_norm"),
            )),
            attention: AttentionNames {
                gate: Some(Cow::Borrowed("self_attn.gate_proj")),
                ..AttentionNames::llama()
            },
            zero_tail_rope: true,
            ..Self::lfm2(prefix)
        }
    }

    /// Qwen3.5 names under `prefix`.
    pub fn qwen3_5(prefix: &str) -> Self {
        Self {
            unit_offset_norms: true,
            gated_query: true,
            ..Self::llama(prefix)
        }
    }

    /// The prefix of layer `index`.
    pub fn layer(&self, index: usize) -> String {
        self.layers.replace("{i}", &index.to_string())
    }
}

/// A decoder family webslm does not know, registered by a downstream crate.
pub trait ModelFamily: Send + Sync + 'static {
    /// The `model_type` values this family loads: `config.json`'s, or a
    /// GGUF file's `general.architecture` (webslm's `config.json` for a GGUF
    /// file carries it as `model_type`, with the file's metadata under
    /// `gguf_metadata`).
    fn model_types(&self) -> &[&str];

    /// Typed hyperparameters. The default reads the usual `config.json`
    /// keys ([`ModelConfig::text`]), which the `config.json` of a GGUF file
    /// fills from llama.cpp's keys (`{arch}.embedding_length`,
    /// `{arch}.block_count`, `{arch}.attention.head_count`...).
    fn text_config(&self, config: &ModelConfig) -> Result<TextConfig> {
        Ok(config.text()?)
    }

    /// Weight names and conventions. `has` tells whether the checkpoint
    /// holds a tensor, for layouts that vary between checkpoints.
    fn layout(&self, config: &ModelConfig, has: &dyn Fn(&str) -> bool) -> Result<DecoderLayout>;
}

type Registry = RwLock<Vec<Arc<dyn ModelFamily>>>;

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
}

/// Registers a family for the rest of the process. A family registered
/// later wins over earlier ones for the same `model_type`, and registered
/// families win over webslm's own.
pub fn register_family(family: impl ModelFamily) {
    let mut families = registry().write().unwrap_or_else(|e| e.into_inner());
    families.push(Arc::new(family));
}

/// The registered family loading `model_type`, if any.
pub fn family(model_type: &str) -> Option<Arc<dyn ModelFamily>> {
    let families = registry().read().unwrap_or_else(|e| e.into_inner());
    families
        .iter()
        .rev()
        .find(|f| f.model_types().contains(&model_type))
        .cloned()
}

/// Every `model_type` registered families load.
pub fn registered_model_types() -> Vec<String> {
    let families = registry().read().unwrap_or_else(|e| e.into_inner());
    let mut types: Vec<String> = families
        .iter()
        .flat_map(|f| f.model_types().iter().map(|t| (*t).to_owned()))
        .collect();
    types.sort();
    types.dedup();
    types
}

/// The typed hyperparameters of `config`: from its registered family when
/// it has one, else [`ModelConfig::text`].
pub fn text_config(config: &ModelConfig) -> Result<TextConfig> {
    match family(&config.model_type) {
        Some(family) => family.text_config(config),
        None => Ok(config.text()?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Renamed;

    impl ModelFamily for Renamed {
        fn model_types(&self) -> &[&str] {
            &["renamed-test-family"]
        }

        fn layout(&self, _: &ModelConfig, has: &dyn Fn(&str) -> bool) -> Result<DecoderLayout> {
            let prefix = if has("x.embed_tokens.weight") {
                "x"
            } else {
                "model"
            };
            Ok(DecoderLayout::llama(prefix))
        }
    }

    #[test]
    fn layouts_and_registry() {
        let llama = DecoderLayout::llama("model");
        assert_eq!(llama.layer(3), "model.layers.3");
        assert_eq!(llama.embed_tokens, "model.embed_tokens.weight");
        let lfm3 = DecoderLayout::lfm3("model");
        assert_eq!(lfm3.final_norm, "model.embedding_norm.weight");
        assert_eq!(lfm3.attention.gate.as_deref(), Some("self_attn.gate_proj"));
        assert_eq!(lfm3.attention.o, "self_attn.o_proj");
        assert_eq!(DecoderLayout::lfm2("m").attention.o, "self_attn.out_proj");

        assert!(family("renamed-test-family").is_none());
        register_family(Renamed);
        let found = family("renamed-test-family").unwrap();
        let config = ModelConfig::from_json(r#"{"model_type": "renamed-test-family"}"#).unwrap();
        let layout = found
            .layout(&config, &|n| n == "x.embed_tokens.weight")
            .unwrap();
        assert_eq!(layout.layers, "x.layers.{i}");
        assert!(registered_model_types().contains(&"renamed-test-family".to_owned()));
    }
}
