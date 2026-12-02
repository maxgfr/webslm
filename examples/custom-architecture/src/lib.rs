//! A custom architecture on webslm's public API, without forking webslm:
//! [maxgfr/neoteny](https://github.com/maxgfr/neoteny)'s Poucet, loaded
//! from its own GGUF file (`general.architecture = "poucet"`).
//!
//! Poucet is a llama-style decoder (pre-norm attention and SwiGLU blocks,
//! rotate-half RoPE, tied embeddings) whose GGUF file uses names of its own
//! (`tok_emb.weight`, `blk.{i}.attn.q.weight`, `out_norm.weight`...), plus a
//! *port*: the read-out of its pointer memory, computed from the residual
//! stream after the first `reader_block_count` blocks. Two parts of the API
//! port it:
//!
//! 1. The backbone is a decoder of webslm's blocks with other tensor names:
//!    [`PoucetFamily`] describes them in a [`DecoderLayout`], and once it is
//!    registered ([`register`]) every webslm loader runs Poucet's GGUF file
//!    like a Hugging Face checkpoint ([`LanguageModel::load`] on a
//!    [`GgufSource`]): Q8_0 blocks kept as they are, CPU or GPU, generation,
//!    sessions, KV-cache reuse. Its hyperparameters come from the file's
//!    llama.cpp-style keys (`poucet.embedding_length`, `poucet.block_count`...),
//!    which webslm already reads.
//! 2. The port is not a decoder block: [`Port`] builds it from the public
//!    blocks ([`RmsNorm`], [`Linear`]) loaded through a [`Loader`], and
//!    computes on the backend from the hidden state webslm returns
//!    ([`ForwardOptions::hidden_states`]).
//!
//! `tests/poucet.rs` checks both against neoteny's own engine
//! (`crates/poucet-engine`) on the published `maxgfr/poucet-demo` file.

use std::sync::Once;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::gguf::GgufSource;
use webslm_core::{ModelConfig, WeightFormat, WeightSource};
use webslm_models::blocks::{AttentionNames, Linear, Loader, RmsNorm};
use webslm_models::family::{DecoderLayout, ModelFamily, register_family};
use webslm_models::{ForwardOptions, LanguageModel, LoadOptions, Logits, ModelError, State};
use webslm_ops::Backend;

pub use webslm_models::Result;

/// `general.architecture` of Poucet's GGUF files.
pub const ARCHITECTURE: &str = "poucet";

/// Poucet's backbone: a llama decoder under Poucet's tensor names.
pub struct PoucetFamily;

impl ModelFamily for PoucetFamily {
    fn model_types(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    fn layout(&self, _: &ModelConfig, _: &dyn Fn(&str) -> bool) -> Result<DecoderLayout> {
        Ok(DecoderLayout {
            embed_tokens: "tok_emb.weight".into(),
            layers: "blk.{i}".into(),
            final_norm: "out_norm.weight".into(),
            // Tied: the file has no output matrix.
            lm_head: "output".into(),
            mixer_norm: "attn_norm".into(),
            mlp_norm: "mlp_norm".into(),
            attention: AttentionNames {
                q: "attn.q".into(),
                k: "attn.k".into(),
                v: "attn.v".into(),
                o: "attn.o".into(),
                ..AttentionNames::llama()
            },
            mlp: ["mlp.gate".into(), "mlp.up".into(), "mlp.down".into()],
            ..DecoderLayout::llama("model")
        })
    }
}

/// Registers [`PoucetFamily`] (once per process).
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_family(PoucetFamily));
}

fn config_error(key: &str) -> ModelError {
    ModelError::Weights(format!("the Poucet file has no `{key}`"))
}

/// The port's settings, from the file's metadata (`gguf_metadata` in the
/// `config.json` webslm makes for a GGUF file).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortConfig {
    /// The port reads the residual stream after this many blocks.
    pub reader_blocks: usize,
    /// `c_t` averages `ρ` over the last `pool_window` positions.
    pub pool_window: usize,
    /// RMSNorm epsilon of the port's norm.
    pub norm_eps: f64,
}

impl PortConfig {
    /// Reads `poucet.reader_block_count`, `poucet.port.pool_window` and the
    /// norm epsilon.
    pub fn from_config(config: &ModelConfig) -> Result<Self> {
        let metadata = config
            .get("gguf_metadata")
            .ok_or_else(|| config_error("gguf_metadata"))?;
        let number = |key: &str| {
            metadata
                .get(key)
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| config_error(key))
        };
        Ok(Self {
            reader_blocks: number("poucet.reader_block_count")? as usize,
            pool_window: number("poucet.port.pool_window").unwrap_or(16.0) as usize,
            norm_eps: number("poucet.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        })
    }
}

/// The read-out of Poucet's pointer memory (neoteny's SPEC §2.3): for each
/// position `t`,
///
/// - `ρ_t = RMSNorm_port(h_t)`, `h_t` the residual stream after the reader
///   blocks;
/// - `c_t` the mean of `ρ` over the last `pool_window` positions;
/// - the address `a_t = unit(W_a c_t + b_a)` and the query
///   `q_t = unit(W_q ρ_t + U_q c_t + b_q)`, `unit(x) = x / ‖x‖`.
pub struct Port<B: Backend> {
    norm: RmsNorm<B>,
    addr: Linear<B>,
    q: Linear<B>,
    qc: Linear<B>,
    /// `1 / sqrt(address_dim)` per value: an RMSNorm with this weight and
    /// no epsilon is `unit`.
    unit: B::Tensor,
    config: PortConfig,
}

/// Port outputs for a run of positions, row-major.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PortOutput {
    /// `ρ`, `[positions, hidden_size]`.
    pub rho: Vec<f32>,
    /// `a`, `[positions, address_dim]`.
    pub address: Vec<f32>,
    /// `q`, `[positions, address_dim]`.
    pub query: Vec<f32>,
}

impl<B: Backend> Port<B> {
    /// Loads `port.*` from the checkpoint, in f32.
    pub async fn load<S: WeightSource>(
        checkpoint: &Checkpoint<S>,
        backend: &B,
        config: PortConfig,
    ) -> Result<Self> {
        let loader = Loader::new(checkpoint, backend, WeightFormat::F32);
        let addr = Linear::load(&loader, "port.addr").await?;
        let dim = addr.out_features();
        let unit = vec![1.0 / (dim as f32).sqrt(); dim];
        Ok(Self {
            norm: RmsNorm::load(&loader, "port.norm.weight", config.norm_eps).await?,
            q: Linear::load(&loader, "port.q").await?,
            qc: Linear::load(&loader, "port.qc").await?,
            unit: backend
                .tensor(&unit, [1, dim])
                .map_err(webslm_models::error::backend)?,
            addr,
            config,
        })
    }

    /// The settings.
    pub fn config(&self) -> PortConfig {
        self.config
    }

    fn unit(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        b.rms_norm(x, &self.unit, 0.0, false)
            .map_err(webslm_models::error::backend)
    }

    /// The port outputs of new positions, from their hidden states
    /// (`[n, hidden_size]` on the backend). `history` holds the `ρ` of the
    /// earlier positions (the pooling window reaches back into it) and
    /// gets the new ones appended.
    pub async fn read(
        &self,
        b: &B,
        hidden: &B::Tensor,
        history: &mut Vec<f32>,
    ) -> Result<PortOutput> {
        let backend = webslm_models::error::backend;
        let rho_t = self.norm.forward(b, hidden)?;
        let rho = b.read(&rho_t).await.map_err(backend)?;
        let d = self.addr.in_features();
        let n = rho.len() / d;
        let start = history.len() / d;
        history.extend_from_slice(&rho);
        // c_t: the mean of the last `pool_window` ρ, summed in position order.
        let mut pooled = vec![0f32; n * d];
        for (i, c) in pooled.chunks_exact_mut(d).enumerate() {
            let t = start + i;
            let lo = (t + 1).saturating_sub(self.config.pool_window);
            for u in lo..=t {
                for (c, &r) in c.iter_mut().zip(&history[u * d..(u + 1) * d]) {
                    *c += r;
                }
            }
            let count = (t + 1 - lo) as f32;
            c.iter_mut().for_each(|v| *v /= count);
        }
        let c = b.tensor(&pooled, [n, d]).map_err(backend)?;
        let address = self.unit(b, &self.addr.forward(b, &c)?)?;
        let query = b
            .add(&self.q.forward(b, &rho_t)?, &self.qc.forward(b, &c)?)
            .map_err(backend)?;
        let query = self.unit(b, &query)?;
        Ok(PortOutput {
            rho,
            address: b.read(&address).await.map_err(backend)?,
            query: b.read(&query).await.map_err(backend)?,
        })
    }
}

/// Poucet: the backbone as a webslm [`LanguageModel`], and its port.
pub struct Poucet<B: Backend> {
    /// The backbone, with the tokenizer and chat template of its directory.
    pub model: LanguageModel<B>,
    /// The memory read-out.
    pub port: Port<B>,
}

/// A sequence: the backbone's state and the `ρ` of its positions.
pub struct PoucetState<B: Backend> {
    pub state: State<B>,
    pub rho: Vec<f32>,
}

/// What [`Poucet::forward`] returns for new positions.
#[derive(Debug, Clone, PartialEq)]
pub struct PoucetOutput {
    /// Logits of every new position, `[n, vocab]`.
    pub logits: Vec<f32>,
    /// The residual stream after the reader blocks, `[n, hidden_size]`.
    pub hidden: Vec<f32>,
    /// The port outputs.
    pub port: PortOutput,
}

impl<B: Backend> Poucet<B> {
    /// Loads Poucet's GGUF file `file` from `source` (a directory or
    /// repository also holding its `tokenizer.json`: the file's own
    /// pre-tokenizer, `line-prefix-punct-v3`, is not one llama.cpp names).
    pub async fn load<S: WeightSource>(
        source: S,
        file: &str,
        backend: B,
        options: &LoadOptions,
    ) -> Result<Self> {
        register();
        let gguf = GgufSource::open(source, file).await?;
        let model = LanguageModel::load(&gguf, backend, options).await?;
        let config = PortConfig::from_config(&model.config)?;
        let checkpoint = Checkpoint::open(&gguf).await?;
        let port = Port::load(&checkpoint, model.model.backend(), config).await?;
        Ok(Self { model, port })
    }

    /// A fresh sequence.
    pub fn new_state(&self) -> Result<PoucetState<B>> {
        Ok(PoucetState {
            state: self.model.model.new_state()?,
            rho: Vec::new(),
        })
    }

    /// Runs `tokens` after the positions of `state`: logits, reader hidden
    /// states and port outputs of each.
    pub async fn forward(
        &self,
        state: &mut PoucetState<B>,
        tokens: &[u32],
    ) -> Result<PoucetOutput> {
        let model = &self.model.model;
        let b = model.backend();
        let reader = self.port.config().reader_blocks;
        let options = ForwardOptions {
            logits: Logits::All,
            hidden_states: vec![reader],
        };
        let start = state.state.len();
        let out = model.forward_tensors(&mut state.state, tokens, start, &options)?;
        let backend = webslm_models::error::backend;
        let logits = match &out.logits {
            Some(t) => b.read(t).await.map_err(backend)?,
            None => Vec::new(),
        };
        let (_, hidden_t) = out
            .hidden_states
            .first()
            .ok_or_else(|| ModelError::State("no hidden state returned".to_owned()))?;
        let hidden = b.read(hidden_t).await.map_err(backend)?;
        let port = self.port.read(b, hidden_t, &mut state.rho).await?;
        Ok(PoucetOutput {
            logits,
            hidden,
            port,
        })
    }
}
