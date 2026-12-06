//! A synthetic model on webslm's public API, without forking the engine.
//! Register a decoder with custom tensor names, then attach a bidirectional
//! sequence classifier built from public blocks and backend operations.

use std::sync::Once;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::gguf::GgufSource;
use webslm_core::{ModelConfig, WeightFormat, WeightSource};
use webslm_models::blocks::{AttentionNames, LayerNorm, Linear, Loader, RmsNorm};
use webslm_models::error::backend;
use webslm_models::family::{DecoderLayout, ModelFamily, register_family};
use webslm_models::{LanguageModel, LoadOptions, ModelError, Result};
use webslm_ops::{Backend, EncoderAttentionParams, Gelu, Rope};

pub const ARCHITECTURE: &str = "synthetic-decoder";

struct SyntheticFamily;

impl ModelFamily for SyntheticFamily {
    fn model_types(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    fn layout(&self, _: &ModelConfig, _: &dyn Fn(&str) -> bool) -> Result<DecoderLayout> {
        Ok(DecoderLayout {
            embed_tokens: "tokens.weight".into(),
            layers: "block.{i}".into(),
            final_norm: "norm.weight".into(),
            mixer_norm: "attention_norm".into(),
            mlp_norm: "mlp_norm".into(),
            attention: AttentionNames {
                q: "query".into(),
                k: "key".into(),
                v: "value".into(),
                o: "projection".into(),
                ..AttentionNames::llama()
            },
            mlp: ["gate".into(), "up".into(), "down".into()],
            ..DecoderLayout::llama("unused")
        })
    }
}

pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_family(SyntheticFamily));
}

/// A custom non-causal head: normalize, attend over the full sequence,
/// activate, normalize again and mean-pool a linear read-out.
pub struct Head<B: Backend> {
    norm: LayerNorm<B>,
    qkv: Linear<B>,
    output_norm: RmsNorm<B>,
    output: Linear<B>,
    rope: Rope,
}

impl<B: Backend> Head<B> {
    pub async fn load<S: WeightSource>(checkpoint: &Checkpoint<S>, b: &B) -> Result<Self> {
        let loader = Loader::new(checkpoint, b, WeightFormat::F32);
        let qkv = Linear::load(&loader, "head.qkv").await?;
        let d = qkv.in_features();
        let output = Linear::load(&loader, "head.output").await?;
        if d == 0
            || !d.is_multiple_of(2)
            || qkv.out_features() != 3 * d
            || output.in_features() != d
        {
            return Err(ModelError::Weights("incompatible head projections".into()));
        }
        let inv_freq = (0..d / 2)
            .map(|i| 10000f32.powf(-((2 * i) as f32) / d as f32))
            .collect();
        Ok(Self {
            norm: LayerNorm::load(&loader, "head.norm", 1e-5).await?,
            qkv,
            output_norm: RmsNorm::load(&loader, "head.output_norm.weight", 1e-5).await?,
            output,
            rope: Rope::new(d, inv_freq),
        })
    }

    /// Takes residual states captured with `ForwardOptions::hidden_states`
    /// (or any sequence of the same width), and returns one pooled vector.
    pub async fn classify(&self, b: &B, hidden: &B::Tensor) -> Result<Vec<f32>> {
        let [n, d] = b.shape(hidden);
        if n == 0 || d != self.qkv.in_features() {
            return Err(ModelError::State("invalid head input shape".into()));
        }
        let x = self.norm.forward(b, hidden)?;
        let qkv = self.qkv.forward(b, &x)?;
        let parts = b.split_cols(&qkv, &[d; 3]).map_err(backend)?;
        let positions = (0..n as u32).collect::<Vec<_>>();
        let q = b.rope(&parts[0], &positions, &self.rope).map_err(backend)?;
        let k = b.rope(&parts[1], &positions, &self.rope).map_err(backend)?;
        let x = b
            .encoder_attention(
                &q,
                &k,
                &parts[2],
                &EncoderAttentionParams {
                    num_heads: 1,
                    head_dim: d,
                    scale: 1.0 / (d as f32).sqrt(),
                    window: None,
                },
            )
            .map_err(backend)?;
        let x = b.gelu(&x, Gelu::Tanh).map_err(backend)?;
        let x = self.output_norm.forward(b, &x)?;
        let values = b
            .read(&self.output.forward(b, &x)?)
            .await
            .map_err(backend)?;
        let mut pooled = vec![0.0; self.output.out_features()];
        for row in values.chunks_exact(pooled.len()) {
            for (sum, &value) in pooled.iter_mut().zip(row) {
                *sum += value / n as f32;
            }
        }
        Ok(pooled)
    }
}

/// The normal language model and the extra head loaded from the same file.
pub struct SyntheticModel<B: Backend> {
    pub decoder: LanguageModel<B>,
    pub head: Head<B>,
}

impl<B: Backend> SyntheticModel<B> {
    pub async fn load<S: WeightSource>(
        source: S,
        file: &str,
        b: B,
        options: &LoadOptions,
    ) -> Result<Self> {
        register();
        let gguf = GgufSource::open(source, file).await?;
        let decoder = LanguageModel::load(&gguf, b, options).await?;
        let checkpoint = Checkpoint::open(&gguf).await?;
        let head = Head::load(&checkpoint, decoder.model.backend()).await?;
        Ok(Self { decoder, head })
    }
}
