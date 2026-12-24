//! Decoder-only text models assembled from [`blocks`](crate::blocks).
//!
//! Four weight layouts are supported:
//!
//! - **llama-like** (`llama`, `mistral`, `qwen2`, `qwen3`): attention in every
//!   layer, optional q/k norms (Qwen3) and projection biases (Qwen2);
//! - **lfm2** (`lfm2`): `layer_types` mixes gated short convolutions and
//!   attention with q/k norms; the final norm is `model.embedding_norm`;
//! - **lfm3** (`lfm3`): LFM2 plus sliding-window attention layers (kept in
//!   a ring buffer), a sigmoid output gate per attention head, "sandwich"
//!   norms after each block, and one RoPE per attention layer type (partial
//!   rotary on full-attention layers, with LFM3's zero-tail layout);
//! - **qwen3.5** (`qwen3_5`, `qwen3_5_text`): Gated DeltaNet linear-attention
//!   layers mixed with full-attention layers whose queries carry an output
//!   gate, zero-centered norms (`1 + w`), and partial multimodal RoPE
//!   (M-RoPE; text tokens use the same position on its three axes). Only
//!   the language model of the vision-language checkpoints is loaded.
//!
//! [`State`] holds the per-layer KV caches, convolution histories and
//! recurrent states, so one model can serve several independent sessions.
//! It also holds the embeddings of the image and video tokens of its
//! sequence ([`MediaSpan`], see [`TextModel::add_media`]): those rows of
//! the input come from a vision encoder instead of the embedding matrix,
//! and keep them to recompute the sequence after a rewind.
//! Full-attention caches grow with the sequence; sliding-window caches,
//! convolution histories and DeltaNet states have a fixed size.
//!
//! A LoRA adapter, merged into the weights or kept unmerged beside them
//! ([`LoadOptions::adapter_mode`]), can be applied at load
//! ([`LoadOptions::adapter`]) or later
//! ([`TextModel::apply_adapter`], see [`crate::adapter`]). Changing the
//! weights invalidates every state: a state filled before the change reads
//! as empty afterwards and is cleared by its next forward pass.

// Adapted from huggingface/candle (candle-transformers/src/models/lfm2.rs and
// llama.rs), licensed under MIT OR Apache-2.0. See THIRD_PARTY.md.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use webslm_core::checkpoint::Checkpoint;
use webslm_core::{
    LayerType, ModelConfig, TensorTransform, TextConfig, WeightCache, WeightFormat, WeightSource,
};
use webslm_ops::{Activations, Backend, KvCacheOptions, KvDtype, KvSnapshot, Shape};

use crate::Architecture;
use crate::adapter::{AdapterMode, AdapterOptions, AdapterReport, ChainTransform};
use crate::blocks::{
    Attention, AttentionConfig, DecoderLayer, DeltaNet, LayerState, Linear, Loader, Mixer, Mlp,
    Replay, RmsNorm, ShortConv,
};
use crate::error::{ModelError, Result, backend};
use crate::eviction::{KvEviction, KvScorer};
use crate::family::DecoderLayout;
use crate::memory::{MemoryEstimate, MemoryReport};
use crate::mtp::{MtpHead, MtpState};

/// Options for [`TextModel::load`].
#[derive(Clone)]
pub struct LoadOptions {
    /// Storage format of the weight matrices. Norms and convolution filters
    /// always stay in f32.
    pub weight_format: WeightFormat,
    /// Storage format of the embedding matrix and the output projection.
    /// `None` uses `weight_format`, except that the 4-bit formats keep them
    /// in `Q8_0`: like llama.cpp, which keeps its
    /// output tensor at higher precision, because 4-bit logits cost far
    /// more accuracy than 4-bit layers.
    pub embedding_format: Option<WeightFormat>,
    /// Largest number of positions a [`State`] holds. Defaults to 4096,
    /// capped by `max_position_embeddings`.
    pub context_length: Option<usize>,
    /// Edits weight matrices in f32 before they are quantized. Its
    /// [`TensorTransform::finish`] runs once loading is done. Weights that
    /// [`TextModel::apply_adapter`] or [`TextModel::remove_adapter`] read
    /// again later do not go through it.
    pub transform: Option<Rc<dyn TensorTransform>>,
    /// A LoRA adapter applied at load, in [`LoadOptions::adapter_mode`]
    /// (see [`crate::adapter`]). It can be removed or swapped later like
    /// one applied with [`TextModel::apply_adapter`].
    pub adapter: Option<AdapterOptions>,
    /// How LoRA adapters run on this model, the one given at load and those
    /// applied later: kept unmerged beside the weights (the default) or
    /// merged into them (see [`AdapterMode`]).
    pub adapter_mode: AdapterMode,
    /// Run on kernels whose results are bit-identical on every target the
    /// backend supports (see [`Backend::set_deterministic`]; on the CPU,
    /// native and wasm32 builds produce the same logits). Loading fails on
    /// backends without such a mode.
    pub deterministic: bool,
    /// Precision of the activations multiplied against block-quantized
    /// weights (see [`Activations`]). [`Activations::F32`] keeps them in
    /// f32 and dequantizes the weights instead: slower on the CPU, but a
    /// checkpoint whose matrices hold exact `Q8_0` values runs in `Q8_0`
    /// with the results of f32 weights. Loading fails on backends that
    /// cannot run it (see [`Backend::set_activations`]).
    pub activations: Activations,
    /// Converted weights from an earlier load of the same checkpoint and
    /// format, read instead of converting again; weights converted now are
    /// offered to it. Matrices a transform or adapter edits skip it.
    pub weight_cache: Option<Rc<dyn WeightCache>>,
    /// Load the vision encoder of a vision-language checkpoint (the
    /// default). `false` runs it as a text-only model, without the memory
    /// of the encoder (Qwen3.5-0.8B's is 100M parameters).
    pub vision: bool,
    /// How full-attention layers store keys and values: f32 (the default)
    /// int8 in the KIVI layout
    /// ([`KvDtype::Int8`](webslm_ops::KvDtype::Int8), about 3.5 times
    /// smaller) or int4, keys per channel and values Hadamard-rotated
    /// ([`KvDtype::Int4`](webslm_ops::KvDtype::Int4), about 6.7 times
    /// smaller). Sliding-window rings stay f32. Loading fails on backends
    /// that cannot store the requested type.
    pub kv_cache: KvCacheOptions,
    /// Opt-in KV eviction for full-attention layers (see
    /// [`crate::eviction`]): their caches never hold more than
    /// [`KvEviction::budget`] positions, whatever the context length.
    pub kv_eviction: Option<KvEviction>,
    /// Load the multi-token prediction head of checkpoints that have one
    /// (Qwen3.5's `mtp.*` tensors, see [`crate::mtp`]), to draft with it
    /// ([`Speculative::Mtp`](crate::Speculative::Mtp), and
    /// [`Speculative::Auto`](crate::Speculative::Auto) when the n-gram
    /// drafts do not pay off). Off by default: the head costs memory
    /// (about 57 MB on Qwen3.5-0.8B in `Q8_0`: its layer, and a copy of
    /// the leading rows of the output projection it drafts over; plus a
    /// one-layer KV cache per generation, 4 KB per position). Ignored for
    /// checkpoints without a head.
    pub mtp: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            weight_format: WeightFormat::Q8_0,
            embedding_format: None,
            context_length: None,
            transform: None,
            adapter: None,
            adapter_mode: AdapterMode::Unmerged,
            deterministic: false,
            activations: Activations::Quantized,
            weight_cache: None,
            vision: true,
            kv_cache: KvCacheOptions::default(),
            kv_eviction: None,
            mtp: false,
        }
    }
}

impl fmt::Debug for LoadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadOptions")
            .field("weight_format", &self.weight_format)
            .field("embedding_format", &self.embedding_format)
            .field("context_length", &self.context_length)
            .field("transform", &self.transform.as_ref().map(|_| "..."))
            .field("adapter", &self.adapter)
            .field("adapter_mode", &self.adapter_mode)
            .field("deterministic", &self.deterministic)
            .field("activations", &self.activations)
            .field("weight_cache", &self.weight_cache.as_ref().map(|_| "..."))
            .field("vision", &self.vision)
            .field("kv_cache", &self.kv_cache)
            .field("kv_eviction", &self.kv_eviction)
            .field("mtp", &self.mtp)
            .finish()
    }
}

/// Which logits [`TextModel::forward_with`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Logits {
    /// Only the last position (generation; the cheap default).
    #[default]
    Last,
    /// Every position (teacher-forced scoring).
    All,
    /// None (only hidden states, or just filling the cache).
    None,
}

/// What [`TextModel::forward_with`] returns besides updating the state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ForwardOptions {
    /// Logits to compute.
    pub logits: Logits,
    /// Hidden states to return, for every position, indexed like
    /// `transformers`' `output_hidden_states`: `0` is the embedding output
    /// and `i` (`1..=num_layers`) the residual stream after decoder layer
    /// `i - 1`, e.g. `[4]` is the output of the fourth layer. All are taken
    /// before the final norm; note that `transformers` applies the final
    /// norm to its last entry (`i == num_layers`), webslm does not.
    pub hidden_states: Vec<usize>,
}

/// Backend tensors produced by [`TextModel::forward_tensors`].
pub struct ForwardTensors<B: Backend> {
    /// `[1, vocab]` for [`Logits::Last`], `[tokens, vocab]` for
    /// [`Logits::All`].
    pub logits: Option<B::Tensor>,
    /// `(index, [tokens, hidden_size])`, in the order requested (see
    /// [`ForwardOptions::hidden_states`] for the indexing).
    pub hidden_states: Vec<(usize, B::Tensor)>,
}

/// Host copy of [`ForwardTensors`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ForwardOutput {
    /// Row-major logits, `vocab` values per position.
    pub logits: Option<Vec<f32>>,
    /// `(index, row-major [tokens, hidden_size])`, indexed like
    /// [`ForwardOptions::hidden_states`].
    pub hidden_states: Vec<(usize, Vec<f32>)>,
}

pub(crate) const DEFAULT_CONTEXT: usize = 4096;

/// A run of image or video tokens whose input embeddings come from a
/// vision encoder (see [`TextModel::add_media`]).
pub struct MediaSpan<B: Backend> {
    /// Position of the first token in the sequence.
    pub start: usize,
    /// Number of tokens.
    pub len: usize,
    /// Fingerprint of the content (the image, the frames, and which run of
    /// it this is): the same tokens with another key are another input.
    pub key: u64,
    /// `[len, hidden_size]` rows replacing the embeddings of the tokens.
    pub embeddings: B::Tensor,
    /// Multimodal RoPE positions of the tokens (three axes, axis-major:
    /// `positions[axis * len + i]`), for models with M-RoPE; `None` places
    /// the tokens like text.
    pub positions: Option<Vec<u32>>,
    /// What the span adds to the positions of the tokens after it (an
    /// M-RoPE image of `h x w` tokens advances positions by `max(h, w)`,
    /// not by `h * w`).
    pub delta: i64,
}

impl<B: Backend> Clone for MediaSpan<B> {
    fn clone(&self) -> Self {
        Self {
            start: self.start,
            len: self.len,
            key: self.key,
            embeddings: self.embeddings.clone(),
            positions: self.positions.clone(),
            delta: self.delta,
        }
    }
}

impl<B: Backend> MediaSpan<B> {
    /// Position one past the last token.
    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

impl<B: Backend> std::fmt::Debug for MediaSpan<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaSpan")
            .field("start", &self.start)
            .field("len", &self.len)
            .field("key", &self.key)
            .field("delta", &self.delta)
            .finish_non_exhaustive()
    }
}

/// Inference state of one sequence: per-layer caches and the tokens fed so
/// far.
pub struct State<B: Backend> {
    layers: Vec<LayerState<B>>,
    tokens: Vec<u32>,
    capacity: usize,
    /// Version of the model weights the caches were computed with.
    version: u64,
    /// The model's current weights version.
    model_version: Arc<AtomicU64>,
    /// Positions run through the network since the state was created.
    computed: usize,
    /// Copies of the layers that cannot rewind, at earlier positions,
    /// shortest first (see [`TextModel::checkpoint_state`]).
    checkpoints: Vec<StateCheckpoint<B>>,
    /// Image and video tokens of the sequence, in order.
    media: Vec<MediaSpan<B>>,
    /// Where the last KV eviction left the full-attention caches.
    evicted: Option<EvictionMark>,
}

/// The full-attention caches right after a KV eviction: they held `rows`
/// positions when the sequence was `position` long; every later position
/// is kept, so position `p >= position` sits in row `rows + p - position`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EvictionMark {
    position: usize,
    rows: usize,
}

/// The layers of a [`State`] that cannot rewind (convolution histories,
/// Gated DeltaNet states, sliding-window ring buffers), copied at one
/// position, so that the state can go back there without recomputing the
/// sequence from its start.
pub(crate) struct StateCheckpoint<B: Backend> {
    /// Positions in the state when the copy was taken.
    len: usize,
    /// One entry per layer, `None` for layers that rewind on their own
    /// (full attention).
    layers: Vec<Option<LayerState<B>>>,
    /// The inputs of the recurrent layers' state updates over the pass run
    /// from this checkpoint ([`TextModel::forward_window`]): the number of
    /// rows and one entry per layer.
    kept: Option<(usize, Vec<Option<Replay<B>>>)>,
}

impl<B: Backend> StateCheckpoint<B> {
    /// Whether a pass from here kept the inputs of its recurrent layers
    /// ([`TextModel::forward_window`]).
    #[cfg(test)]
    pub(crate) fn keeps_inputs(&self) -> bool {
        self.kept.is_some()
    }
}

/// A host copy of a [`State`] ([`TextModel::export_state`]), which
/// [`TextModel::import_state`] turns back into a state that continues
/// exactly like the exported one: the persistent prefix cache
/// ([`crate::prefix_cache`]) stores these.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSnapshot {
    /// The tokens the state holds.
    pub tokens: Vec<u32>,
    /// One entry per decoder layer.
    pub layers: Vec<LayerSnapshot>,
}

/// One layer of a [`StateSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub enum LayerSnapshot {
    /// Keys and values (only the window of a sliding-window ring).
    Attention(KvSnapshot),
    /// A short-convolution history.
    Conv(Vec<f32>),
    /// A Gated DeltaNet layer: its convolution history and recurrent state
    /// (`None`: zeros, not allocated yet), with its shape.
    DeltaNet {
        conv: Vec<f32>,
        state: Option<(Shape, Vec<f32>)>,
    },
}

/// Most checkpoints a state keeps (the latest ones): two per chat turn
/// (end of the history, end of the prompt) for the last two turns.
pub const MAX_CHECKPOINTS: usize = 4;

impl<B: Backend> State<B> {
    /// Whether the model's weights changed (an adapter was applied or
    /// removed) since the caches were filled.
    pub fn is_stale(&self) -> bool {
        self.version != self.model_version.load(Ordering::Acquire)
    }

    /// Number of positions processed (0 once the state is stale).
    pub fn len(&self) -> usize {
        self.tokens().len()
    }

    /// Whether no token was processed yet.
    pub fn is_empty(&self) -> bool {
        self.tokens().is_empty()
    }

    /// The tokens processed, in order (none once the state is stale).
    pub fn tokens(&self) -> &[u32] {
        if self.is_stale() { &[] } else { &self.tokens }
    }

    /// Largest number of positions this state can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Positions run through the network since this state was created
    /// (copies start from the count of their original), recomputations
    /// included: what prefix reuse and forking save shows up here.
    pub fn computed(&self) -> usize {
        self.computed
    }

    /// Carries a computation count over to a restored copy.
    pub(crate) fn set_computed(&mut self, computed: usize) {
        self.computed = computed;
    }

    /// Positions of the checkpoints held (see
    /// [`TextModel::checkpoint_state`]), shortest first.
    pub fn checkpoints(&self) -> Vec<usize> {
        if self.is_stale() {
            return Vec::new();
        }
        self.checkpoints.iter().map(|c| c.len).collect()
    }

    /// The image and video tokens of the sequence (see
    /// [`TextModel::add_media`]), in order; spans added ahead of the
    /// tokens they cover are included.
    pub fn media(&self) -> &[MediaSpan<B>] {
        if self.is_stale() { &[] } else { &self.media }
    }

    /// Drops the media spans that start at or after `len` (registered
    /// ahead of tokens that never ran).
    pub(crate) fn forget_media_from(&mut self, len: usize) {
        self.media.retain(|m| m.start < len);
    }

    /// Forgets the media spans starting at or after `len` and cuts the one
    /// crossing it.
    fn truncate_media(&mut self, len: usize) {
        self.media.retain(|m| m.start < len);
        if let Some(last) = self.media.last_mut()
            && last.end() > len
        {
            let keep = len - last.start;
            last.positions = last.positions.as_ref().map(|p| {
                (0..3)
                    .flat_map(|axis| p[axis * last.len..][..keep].to_vec())
                    .collect()
            });
            last.len = keep;
            // The embeddings are sliced when the span is used.
        }
    }

    /// Positions held by each full-attention cache: the sequence length,
    /// or less once KV eviction dropped some ([`LoadOptions::kv_eviction`]).
    pub fn kv_rows(&self) -> usize {
        self.rows_at(self.len())
    }

    /// Positions evicted from each full-attention cache so far.
    pub fn evicted(&self) -> usize {
        self.len() - self.kv_rows()
    }

    /// The per-layer states.
    #[cfg(test)]
    pub(crate) fn layer_states(&self) -> &[LayerState<B>] {
        &self.layers
    }

    /// The rows of a full-attention cache holding the first `len`
    /// positions (`len` at or after the last eviction).
    fn rows_at(&self, len: usize) -> usize {
        match self.evicted {
            Some(mark) if len >= mark.position => mark.rows + len - mark.position,
            _ => len,
        }
    }
}

/// A decoder-only language model.
pub struct TextModel<B: Backend> {
    backend: B,
    architecture: Architecture,
    embed_tokens: B::Weight,
    /// `None` when the output projection is tied to the embeddings.
    lm_head: Option<Linear<B>>,
    layers: Vec<DecoderLayer<B>>,
    final_norm: RmsNorm<B>,
    hidden_size: usize,
    vocab_size: usize,
    context_length: usize,
    weight_format: WeightFormat,
    /// Bumped every time an adapter changes the weights.
    pub(crate) weights_version: Arc<AtomicU64>,
    /// How adapters run.
    adapter_mode: AdapterMode,
    /// The adapter applied to the model.
    pub(crate) adapter: RefCell<Option<AdapterReport>>,
    /// How full-attention caches are stored.
    kv_cache: KvCacheOptions,
    /// KV eviction of full-attention layers.
    kv_eviction: Option<KvEviction>,
    /// The memory estimate checked before loading.
    memory: MemoryEstimate,
    /// The multi-token prediction head ([`LoadOptions::mtp`]), boxed:
    /// most models have none.
    mtp: Option<Box<MtpHead<B>>>,
}

impl<B: Backend> TextModel<B> {
    /// Loads the model described by `config` from `checkpoint`, one tensor
    /// at a time, converting matrices to `options.weight_format`.
    pub async fn load<S: WeightSource>(
        config: &ModelConfig,
        checkpoint: &Checkpoint<S>,
        mut backend: B,
        options: &LoadOptions,
    ) -> Result<Self> {
        if options.deterministic && !backend.set_deterministic(true) {
            return Err(ModelError::NoDeterministicMode(backend.name()));
        }
        if !backend.set_activations(options.activations) {
            return Err(ModelError::UnsupportedActivations {
                backend: backend.name(),
                activations: options.activations,
            });
        }
        // A registered family wins over webslm's own.
        let custom = crate::family::family(&config.model_type);
        if custom.is_none() && crate::speech::is_speech_type(&config.model_type) {
            return Err(ModelError::UnsupportedTask(format!(
                "`{}` is a speech recognition model: load it as `SpeechModel` and call `transcribe`",
                config.model_type
            )));
        }
        if custom.is_none() && crate::encoder::is_encoder_type(&config.model_type) {
            return Err(ModelError::UnsupportedTask(format!(
                "`{}` is an embedding model: load it as an encoder (`EncoderModel`) and call `embed`",
                config.model_type
            )));
        }
        let architecture = match &custom {
            Some(_) => Architecture::Custom,
            None => Architecture::from_config(config)
                .ok_or_else(|| ModelError::UnsupportedArchitecture(config.model_type.clone()))?,
        };
        let text = match &custom {
            Some(family) => family.text_config(config)?,
            None => config.text()?,
        };
        // Vision-language checkpoints keep the language model under
        // `model.language_model` (SmolVLM: `model.text_model`).
        let prefix = if checkpoint.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if checkpoint.contains("model.text_model.embed_tokens.weight") {
            "model.text_model"
        } else {
            "model"
        };
        let layout = match (&custom, architecture) {
            (Some(family), _) => family.layout(config, &|name| checkpoint.contains(name))?,
            (
                None,
                Architecture::Llama
                | Architecture::Qwen2
                | Architecture::Qwen3
                | Architecture::SmolVlm,
            ) => DecoderLayout::llama(prefix),
            (None, Architecture::Lfm2 | Architecture::Lfm2Vl) => DecoderLayout::lfm2(prefix),
            (None, Architecture::Lfm3) => DecoderLayout::lfm3(prefix),
            (None, Architecture::Qwen3_5) => DecoderLayout::qwen3_5(prefix),
            (None, Architecture::Custom) => {
                return Err(ModelError::UnsupportedArchitecture(
                    config.model_type.clone(),
                ));
            }
        };
        if !backend.supports_kv_dtype(options.kv_cache.dtype) {
            return Err(ModelError::State(format!(
                "the {} backend cannot store {} KV caches",
                backend.name(),
                options.kv_cache.dtype
            )));
        }
        if let Some(policy) = &options.kv_eviction {
            policy.validate()?;
        }
        // Fail before uploading anything when the model cannot fit.
        let memory = crate::memory::estimate_memory(config, checkpoint, options)?;
        memory.check(&backend.memory_limits(), backend.name())?;
        let adapter_mode = options.adapter_mode;
        // An unmerged adapter is applied once the layers are loaded.
        let merge = options
            .adapter
            .as_ref()
            .filter(|_| adapter_mode == AdapterMode::Merged)
            .map(AdapterOptions::merge);
        let chain;
        let transform: Option<&dyn TensorTransform> =
            match (merge.as_ref(), options.transform.as_deref()) {
                (Some(merge), Some(user)) => {
                    chain = ChainTransform([merge as &dyn TensorTransform, user]);
                    Some(&chain)
                }
                (Some(merge), None) => Some(merge),
                (None, user) => user,
            };
        let loader = Loader {
            checkpoint,
            backend: &backend,
            format: options.weight_format,
            transform,
            cache: options.weight_cache.as_deref(),
        };

        let embed_name: &str = &layout.embed_tokens;
        let embed_shape = loader.shape(embed_name)?;
        let [vocab_size @ 1..=usize::MAX, hidden_size @ 1..=usize::MAX] = embed_shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{embed_name}` has shape {embed_shape:?}"
            )));
        };

        let attention_config = AttentionConfig {
            head_dim: text.head_dim(),
            norm_eps: text.norm_eps,
            zero_tail_rope: layout.zero_tail_rope,
            gated_query: layout.gated_query,
            unit_offset_norms: layout.unit_offset_norms,
        };
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        for (i, layer_type) in text.layer_types.iter().enumerate() {
            let prefix = layout.layer(i);
            layers.push(
                load_layer(
                    &loader,
                    &layout,
                    &text,
                    &attention_config,
                    &prefix,
                    layer_type,
                )
                .await?,
            );
        }

        let embedding_format = crate::memory::embedding_format(options);
        let embedding_loader = Loader {
            format: embedding_format,
            ..loader
        };
        let lm_head_name = &format!("{}.weight", layout.lm_head);
        let tied = text.tie_word_embeddings == Some(true) || !loader.has(lm_head_name);
        let mtp_wanted = options.mtp && custom.is_none() && loader.has(crate::mtp::MTP_FC);
        // The MTP head drafts over the leading rows of the output
        // projection (see `crate::mtp::DRAFT_VOCAB`).
        let (embed_tokens, draft_head) = if mtp_wanted {
            let head = embedding_loader
                .host_weight(if tied { embed_name } else { lm_head_name })
                .await?;
            let draft = crate::mtp::leading_rows(&head, crate::mtp::DRAFT_VOCAB)
                .map(|rows| backend.upload_weight(rows))
                .transpose()
                .map_err(crate::error::backend)?;
            let embed = if tied {
                backend.upload_weight(head).map_err(crate::error::backend)?
            } else {
                drop(head);
                embedding_loader.weight(embed_name).await?
            };
            (embed, draft)
        } else {
            (embedding_loader.weight(embed_name).await?, None)
        };
        let lm_head = if tied {
            None
        } else {
            let head = Linear::load(&embedding_loader, &layout.lm_head).await?;
            if head.in_features() != hidden_size {
                return Err(ModelError::Weights(format!(
                    "lm_head takes {} inputs, hidden size is {hidden_size}",
                    head.in_features()
                )));
            }
            Some(head)
        };
        let final_norm = RmsNorm::load_with(
            &loader,
            &layout.final_norm,
            text.norm_eps,
            layout.unit_offset_norms,
        )
        .await?;
        let mtp = if mtp_wanted {
            let layer = load_layer(
                &loader,
                &layout,
                &text,
                &attention_config,
                crate::mtp::MTP_LAYER,
                &LayerType::FullAttention,
            )
            .await?;
            Some(Box::new(
                MtpHead::load(
                    &loader,
                    &embedding_loader,
                    layer,
                    draft_head,
                    hidden_size,
                    text.norm_eps,
                    layout.unit_offset_norms,
                )
                .await?,
            ))
        } else {
            None
        };
        if let Some(transform) = &options.transform {
            transform.finish()?;
        }
        let vocab_size = lm_head.as_ref().map_or(vocab_size, Linear::out_features);

        let context_length = options.context_length.unwrap_or_else(|| {
            text.max_position_embeddings
                .map_or(DEFAULT_CONTEXT, |max| max.min(DEFAULT_CONTEXT))
        });
        let weight_format = if backend.supports_format(options.weight_format) {
            options.weight_format
        } else {
            WeightFormat::F32
        };
        let model = Self {
            backend,
            architecture,
            embed_tokens,
            lm_head,
            layers,
            final_norm,
            hidden_size,
            vocab_size,
            context_length,
            weight_format,
            weights_version: Arc::new(AtomicU64::new(0)),
            adapter_mode,
            adapter: RefCell::new(None),
            kv_cache: options.kv_cache,
            kv_eviction: options.kv_eviction,
            memory,
            mtp,
        };
        match (&options.adapter, &merge) {
            (Some(adapter), Some(merge)) => {
                let report = model.check_merged_adapter(adapter, merge)?;
                *model.adapter.borrow_mut() = Some(report);
            }
            (Some(adapter), None) => {
                model.set_unmerged_adapter(&adapter.adapter, adapter.scale)?;
            }
            (None, _) => {}
        }
        // A GPU reports failed uploads (out of memory) asynchronously.
        model
            .backend
            .synchronize()
            .await
            .map_err(crate::error::backend)?;
        Ok(model)
    }

    /// The backend the model runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The architecture family.
    pub fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// Size of the residual stream.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Number of logits per position.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Default capacity of a new [`State`].
    pub fn context_length(&self) -> usize {
        self.context_length
    }

    /// Storage format of the weight matrices.
    pub fn weight_format(&self) -> WeightFormat {
        self.weight_format
    }

    /// The decoder layers.
    pub fn layers(&self) -> &[DecoderLayer<B>] {
        &self.layers
    }

    /// Every linear layer, decoder layers first, then the output projection
    /// when it is not tied to the embeddings.
    pub fn linears(&self) -> Vec<&Linear<B>> {
        let mut linears: Vec<&Linear<B>> =
            self.layers.iter().flat_map(DecoderLayer::linears).collect();
        linears.extend(self.lm_head.as_ref());
        linears
    }

    /// How LoRA adapters run on this model ([`LoadOptions::adapter_mode`]).
    pub fn adapter_mode(&self) -> AdapterMode {
        self.adapter_mode
    }

    /// The adapter applied to the model, if any.
    pub fn adapter(&self) -> Option<AdapterReport> {
        self.adapter.borrow().clone()
    }

    /// Whether the output projection reuses the embedding matrix.
    pub fn ties_embeddings(&self) -> bool {
        self.lm_head.is_none()
    }

    /// Whether some layers carry state that cannot be rewound to an earlier
    /// position: convolution histories (LFM2, LFM3), Gated DeltaNet states
    /// (Qwen3.5) or sliding-window ring buffers (LFM3). Such states are
    /// rewound by recomputing them ([`TextModel::truncate_state`]).
    pub fn has_recurrent_state(&self) -> bool {
        self.layers.iter().any(|l| l.mixer.is_recurrent())
    }

    /// Whether a rewind after a speculative pass brings the layers that
    /// cannot rewind back from inputs the pass kept, with no new pass over
    /// the network ([`TextModel::forward_window`]): models whose only such
    /// layers are convolutions and Gated DeltaNet layers, not
    /// sliding-window rings.
    pub(crate) fn replays_windows(&self) -> bool {
        !self
            .layers
            .iter()
            .any(|l| matches!(&l.mixer, Mixer::Attention(attn) if attn.sliding_window().is_some()))
    }

    /// A fresh state holding up to [`TextModel::context_length`] positions.
    pub fn new_state(&self) -> Result<State<B>> {
        self.new_state_with_capacity(self.context_length)
    }

    /// A fresh state holding up to `capacity` positions.
    pub fn new_state_with_capacity(&self, capacity: usize) -> Result<State<B>> {
        // With eviction, full-attention caches never hold more than the
        // budget.
        let rows = self
            .kv_eviction
            .map_or(capacity, |policy| capacity.min(policy.budget));
        let layers = self
            .layers
            .iter()
            .map(|l| l.new_state_with(&self.backend, rows, capacity, &self.kv_cache))
            .collect::<Result<_>>()?;
        Ok(State {
            layers,
            tokens: Vec::new(),
            capacity,
            version: self.weights_version.load(Ordering::Acquire),
            model_version: Arc::clone(&self.weights_version),
            computed: 0,
            checkpoints: Vec::new(),
            media: Vec::new(),
            evicted: None,
        })
    }

    /// How full-attention layers store their KV caches
    /// ([`LoadOptions::kv_cache`]).
    pub fn kv_cache_options(&self) -> KvCacheOptions {
        self.kv_cache
    }

    /// The KV eviction policy of full-attention layers
    /// ([`LoadOptions::kv_eviction`]).
    pub fn kv_eviction(&self) -> Option<KvEviction> {
        self.kv_eviction
    }

    /// The memory estimate checked before loading (see [`crate::memory`]).
    pub fn memory_estimate(&self) -> MemoryEstimate {
        self.memory
    }

    /// Weights, KV cache and scratch memory with the backend's limits.
    pub fn memory_report(&self) -> MemoryReport {
        MemoryReport {
            estimate: self.memory,
            kv_cache: self.kv_cache,
            kv_budget: self.kv_eviction.map(|policy| policy.budget),
            limits: self.backend.memory_limits(),
        }
    }

    /// Bytes the caches of `state` hold now: KV caches as the backend
    /// reports them ([`Backend::kv_bytes`]), `None` when it cannot tell.
    pub fn state_kv_bytes(&self, state: &State<B>) -> Option<u64> {
        state
            .layers
            .iter()
            .map(|layer| match layer {
                LayerState::Attention(cache) => self.backend.kv_bytes(cache),
                _ => Some(0),
            })
            .sum()
    }

    /// An independent copy of `state` (to fork a sequence or snapshot it).
    /// Fails on backends that cannot copy caches (see
    /// [`Backend::kv_copy`]), for a state of another model, and for one
    /// computed before the weights changed ([`State::is_stale`]).
    pub fn copy_state(&self, state: &State<B>) -> Result<State<B>> {
        if !Arc::ptr_eq(&state.model_version, &self.weights_version) {
            return Err(ModelError::State(
                "the state was computed by another model".to_owned(),
            ));
        }
        // Caches computed with other weights would be dropped on the copy's
        // first use: say so instead of handing out an empty copy.
        if state.is_stale() {
            return Err(ModelError::State(
                "the model's weights changed (adapter) since this state was computed; reset it instead of copying it".to_owned(),
            ));
        }
        let layers = state
            .layers
            .iter()
            .map(|layer| self.copy_layer(layer))
            .collect::<Result<_>>()?;
        Ok(State {
            layers,
            tokens: state.tokens.clone(),
            capacity: state.capacity,
            computed: state.computed,
            version: state.version,
            model_version: Arc::clone(&state.model_version),
            checkpoints: Vec::new(),
            media: state.media.clone(),
            evicted: state.evicted,
        })
    }

    /// An independent copy of one layer's state.
    fn copy_layer(&self, layer: &LayerState<B>) -> Result<LayerState<B>> {
        let unsupported = || {
            ModelError::State(format!(
                "the {} backend cannot copy sequence states",
                self.backend.name()
            ))
        };
        match layer {
            LayerState::Attention(cache) => self
                .backend
                .kv_copy(cache)
                .ok_or_else(unsupported)?
                .map(LayerState::Attention)
                .map_err(backend),
            LayerState::Conv(conv) => self
                .backend
                .conv_copy(conv)
                .ok_or_else(unsupported)?
                .map(LayerState::Conv)
                .map_err(backend),
            // The recurrent state is never modified in place (see
            // `Backend::gated_delta_net`): the copy shares it.
            LayerState::DeltaNet { conv, state } => self
                .backend
                .conv_copy(conv)
                .ok_or_else(unsupported)?
                .map(|conv| LayerState::DeltaNet {
                    conv,
                    state: state.clone(),
                })
                .map_err(backend),
        }
    }

    /// Saves the layers of `state` that cannot rewind (see
    /// [`TextModel::has_recurrent_state`]) at its current length, so that a
    /// later [`TextModel::truncate_state`] to this length or beyond resumes
    /// from here instead of recomputing the sequence from its start (a chat
    /// whose next prompt differs from the cache after the history, as when
    /// a template drops the reasoning of earlier answers). Only the last
    /// [`MAX_CHECKPOINTS`] are kept. Costs a copy of those layers (no copy
    /// of the full-attention caches). Returns `false`, keeping nothing, for
    /// models that can rewind, for an empty or stale state, and on backends
    /// that cannot copy states.
    pub fn checkpoint_state(&self, state: &mut State<B>) -> bool {
        if !self.has_recurrent_state() || state.is_stale() || state.is_empty() {
            return false;
        }
        let len = state.len();
        if state.checkpoints.last().is_some_and(|c| c.len == len) {
            return true;
        }
        let layers: Result<Vec<_>> = self
            .layers
            .iter()
            .zip(&state.layers)
            .map(|(layer, layer_state)| {
                if layer.mixer.is_recurrent() {
                    self.copy_layer(layer_state).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect();
        let Ok(layers) = layers else {
            return false;
        };
        state.checkpoints.retain(|c| c.len < len);
        state.checkpoints.push(StateCheckpoint {
            len,
            layers,
            kept: None,
        });
        if state.checkpoints.len() > MAX_CHECKPOINTS {
            state.checkpoints.remove(0);
        }
        true
    }

    /// Puts `state` back at `checkpoint`: restores its layers that cannot
    /// rewind and rewinds the others. `false` (and the state unchanged)
    /// when a copy fails.
    fn restore_checkpoint(&self, state: &mut State<B>, checkpoint: &StateCheckpoint<B>) -> bool {
        let mut restored = Vec::with_capacity(checkpoint.layers.len());
        for saved in &checkpoint.layers {
            match saved.as_ref().map(|layer| self.copy_layer(layer)) {
                Some(Ok(layer)) => restored.push(Some(layer)),
                Some(Err(_)) => return false,
                None => restored.push(None),
            }
        }
        let rows = state.rows_at(checkpoint.len);
        for (layer, saved) in state.layers.iter_mut().zip(restored) {
            match (layer, saved) {
                (layer, Some(saved)) => *layer = saved,
                (LayerState::Attention(cache), None) => {
                    self.backend.kv_truncate(cache, rows);
                }
                // Layers without a copy are full-attention ones.
                (_, None) => {}
            }
        }
        state.tokens.truncate(checkpoint.len);
        true
    }

    /// A copy of the layers of `state` that cannot rewind, taken before a
    /// speculative verification pass so that rejected positions can be
    /// dropped ([`TextModel::rewind_window`]). `None` for models whose
    /// layers all rewind on their own (full attention).
    pub(crate) fn window_checkpoint(&self, state: &State<B>) -> Result<Option<StateCheckpoint<B>>> {
        if !self.has_recurrent_state() {
            return Ok(None);
        }
        let layers = self
            .layers
            .iter()
            .zip(&state.layers)
            .map(|(layer, layer_state)| {
                if layer.mixer.is_recurrent() {
                    self.copy_layer(layer_state).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<_>>()?;
        Ok(Some(StateCheckpoint {
            len: state.len(),
            layers,
            kept: None,
        }))
    }

    /// Rewinds `state` to its first `len` positions after a speculative
    /// pass: attention caches forget the later positions; with a
    /// [`TextModel::window_checkpoint`], the layers that cannot rewind are
    /// restored from it and brought to position `len` again, so the state
    /// is exactly the one those tokens would have left: from the inputs
    /// the pass kept ([`TextModel::forward_window`]) when it has them
    /// (convolution histories and Gated DeltaNet states run again alone,
    /// with no projection), else by running the network again over the
    /// positions from the checkpoint to `len`.
    pub(crate) fn rewind_window(
        &self,
        state: &mut State<B>,
        checkpoint: Option<&StateCheckpoint<B>>,
        len: usize,
    ) -> Result<()> {
        if len >= state.len() {
            return Ok(());
        }
        let Some(checkpoint) = checkpoint.filter(|c| c.len <= len && !state.is_stale()) else {
            return if self.truncate_state(state, len) {
                Ok(())
            } else {
                Err(ModelError::State(format!(
                    "could not rewind the state to {len} positions"
                )))
            };
        };
        if let Some((rows, kept)) = &checkpoint.kept
            && len - checkpoint.len <= *rows
            && let Some(replayed) = self.replay_window(state, checkpoint, kept, len)
        {
            return replayed;
        }
        let tokens = state.tokens[checkpoint.len..len].to_vec();
        if !self.restore_checkpoint(state, checkpoint) {
            // No copy: recompute from an earlier checkpoint or the start.
            return if self.truncate_state(state, len) {
                Ok(())
            } else {
                Err(ModelError::State(format!(
                    "could not rewind the state to {len} positions"
                )))
            };
        }
        if tokens.is_empty() {
            return Ok(());
        }
        let options = ForwardOptions {
            logits: Logits::None,
            hidden_states: Vec::new(),
        };
        self.forward_tensors(state, &tokens, checkpoint.len, &options)
            .map(|_| ())
    }

    /// [`TextModel::rewind_window`] from the inputs kept by the pass:
    /// restores the layers that cannot rewind from `checkpoint` and runs
    /// their state updates again over the first `len - checkpoint.len`
    /// kept rows; attention caches drop the later positions. `None`
    /// (nothing changed) when a layer's copy fails.
    fn replay_window(
        &self,
        state: &mut State<B>,
        checkpoint: &StateCheckpoint<B>,
        kept: &[Option<Replay<B>>],
        len: usize,
    ) -> Option<Result<()>> {
        let mut restored = Vec::with_capacity(checkpoint.layers.len());
        for saved in &checkpoint.layers {
            match saved.as_ref().map(|layer| self.copy_layer(layer)) {
                Some(Ok(layer)) => restored.push(Some(layer)),
                Some(Err(_)) => return None,
                None => restored.push(None),
            }
        }
        let rows = len - checkpoint.len;
        let kv_rows = state.rows_at(len);
        let b = &self.backend;
        let mut replayed = Ok(());
        for (((layer, layer_state), saved), kept) in self
            .layers
            .iter()
            .zip(&mut state.layers)
            .zip(restored)
            .zip(kept)
        {
            match saved {
                Some(saved) => {
                    *layer_state = saved;
                    if rows > 0 && replayed.is_ok() {
                        replayed = match kept {
                            Some(kept) => layer.replay(b, layer_state, kept, rows),
                            None => Err(ModelError::State(
                                "no kept inputs for a recurrent layer".to_owned(),
                            )),
                        };
                    }
                }
                None => {
                    if let LayerState::Attention(cache) = layer_state {
                        b.kv_truncate(cache, kv_rows);
                    }
                }
            }
        }
        if let Err(e) = replayed {
            self.reset_state(state);
            return Some(Err(e));
        }
        state.tokens.truncate(len);
        Some(Ok(()))
    }

    /// Why `state` cannot be exported ([`TextModel::export_state`]), or
    /// `None` when it can: a stale state, image or video tokens, KV
    /// eviction, or an adapter applied with unmerged weights changing.
    pub fn export_blocker(&self, state: &State<B>) -> Option<&'static str> {
        if state.is_stale() {
            Some("the weights changed since the state was computed")
        } else if self.kv_eviction.is_some() {
            Some("KV eviction is on")
        } else if !state.media.is_empty() {
            Some("the sequence holds image or video tokens")
        } else if self.adapter.borrow().is_some() {
            Some("an adapter is applied")
        } else {
            None
        }
    }

    /// A size the entry of `state` ([`TextModel::export_state`]) reaches for
    /// sure, computed without exporting anything: the keys and values of
    /// its attention layers, without the scales of quantized ones.
    pub fn least_exported_bytes(&self, state: &State<B>) -> u64 {
        let attention = self.layers.iter().filter_map(|layer| match layer.mixer() {
            Mixer::Attention(attention) => Some(attention),
            _ => None,
        });
        attention
            .map(|attention| {
                let rows = match attention.sliding_window() {
                    Some(window) => state.len().min(window.saturating_sub(1)),
                    None => state.len(),
                };
                let values = (2 * rows * attention.num_kv_heads() * attention.head_dim()) as u64;
                match self.kv_cache.dtype {
                    KvDtype::F32 => 4 * values,
                    KvDtype::Int8 => values,
                    KvDtype::Int4 => values / 2,
                }
            })
            .sum()
    }

    /// A host copy of `state` (every layer: KV caches, the window of
    /// sliding-window rings, convolution histories and Gated DeltaNet
    /// states), which [`TextModel::import_state`] loads back bit for bit.
    /// Fails for the states [`TextModel::export_blocker`] names, and on
    /// backends that cannot export caches ([`Backend::kv_export`]).
    pub async fn export_state(&self, state: &State<B>) -> Result<StateSnapshot> {
        if let Some(reason) = self.export_blocker(state) {
            return Err(ModelError::State(format!(
                "cannot export the state: {reason}"
            )));
        }
        let unsupported = || {
            ModelError::State(format!(
                "the {} backend cannot export this state",
                self.backend.name()
            ))
        };
        let mut layers = Vec::with_capacity(state.layers.len());
        for layer in &state.layers {
            layers.push(match layer {
                LayerState::Attention(cache) => LayerSnapshot::Attention(
                    self.backend
                        .kv_export(cache)
                        .await
                        .ok_or_else(unsupported)?
                        .map_err(backend)?,
                ),
                LayerState::Conv(conv) => LayerSnapshot::Conv(
                    self.backend
                        .conv_export(conv)
                        .await
                        .ok_or_else(unsupported)?
                        .map_err(backend)?,
                ),
                LayerState::DeltaNet { conv, state } => {
                    let conv = self
                        .backend
                        .conv_export(conv)
                        .await
                        .ok_or_else(unsupported)?
                        .map_err(backend)?;
                    let state = match state {
                        Some(tensor) => Some((
                            self.backend.shape(tensor),
                            self.backend.read(tensor).await.map_err(backend)?,
                        )),
                        None => None,
                    };
                    LayerSnapshot::DeltaNet { conv, state }
                }
            });
        }
        Ok(StateSnapshot {
            tokens: state.tokens.clone(),
            layers,
        })
    }

    /// A state of `capacity` positions holding `snapshot` (see
    /// [`TextModel::export_state`]). Fails when the snapshot does not fit
    /// this model (layers, shapes, KV storage) or the capacity, and on
    /// backends that cannot import caches.
    pub fn import_state(&self, snapshot: &StateSnapshot, capacity: usize) -> Result<State<B>> {
        let mismatch = |what: String| ModelError::State(format!("cannot import the state: {what}"));
        if snapshot.layers.len() != self.layers.len() {
            return Err(mismatch(format!(
                "{} layers for a model of {}",
                snapshot.layers.len(),
                self.layers.len()
            )));
        }
        if snapshot.tokens.len() > capacity {
            return Err(mismatch(format!(
                "{} positions do not fit in {capacity}",
                snapshot.tokens.len()
            )));
        }
        let unsupported = || {
            ModelError::State(format!(
                "the {} backend cannot import states",
                self.backend.name()
            ))
        };
        let mut state = self.new_state_with_capacity(capacity)?;
        let len = snapshot.tokens.len();
        for (i, (layer, saved)) in state.layers.iter_mut().zip(&snapshot.layers).enumerate() {
            match (layer, saved) {
                (LayerState::Attention(cache), LayerSnapshot::Attention(kv)) => {
                    if kv.len != len {
                        return Err(mismatch(format!(
                            "layer {i} holds {} positions, the sequence {len}",
                            kv.len
                        )));
                    }
                    self.backend
                        .kv_import(cache, kv)
                        .ok_or_else(unsupported)?
                        .map_err(backend)?;
                }
                (LayerState::Conv(conv), LayerSnapshot::Conv(history)) => {
                    self.backend
                        .conv_import(conv, history)
                        .ok_or_else(unsupported)?
                        .map_err(backend)?;
                }
                (
                    LayerState::DeltaNet { conv, state },
                    LayerSnapshot::DeltaNet {
                        conv: history,
                        state: saved,
                    },
                ) => {
                    self.backend
                        .conv_import(conv, history)
                        .ok_or_else(unsupported)?
                        .map_err(backend)?;
                    if let Mixer::DeltaNet(net) = &self.layers[i].mixer
                        && let Some((shape, values)) = saved
                    {
                        if *shape != net.params().state_shape() {
                            return Err(mismatch(format!(
                                "layer {i} has a recurrent state of {shape:?}, expected {:?}",
                                net.params().state_shape()
                            )));
                        }
                        *state = Some(self.backend.tensor(values, *shape).map_err(backend)?);
                    }
                }
                _ => return Err(mismatch(format!("layer {i} is of another kind"))),
            }
        }
        state.tokens = snapshot.tokens.clone();
        Ok(state)
    }

    /// Clears a state so it can start a new sequence.
    pub fn reset_state(&self, state: &mut State<B>) {
        for layer in &mut state.layers {
            match layer {
                LayerState::Attention(cache) => self.backend.kv_truncate(cache, 0),
                LayerState::Conv(conv) => self.backend.conv_reset(conv),
                LayerState::DeltaNet { conv, state } => {
                    self.backend.conv_reset(conv);
                    *state = None;
                }
            }
        }
        state.tokens.clear();
        state.checkpoints.clear();
        state.media.clear();
        state.evicted = None;
        state.version = self.weights_version.load(Ordering::Acquire);
    }

    /// Rewinds a state to its first `len` positions.
    ///
    /// Attention caches simply forget the later positions. States that
    /// cannot be rewound (see [`TextModel::has_recurrent_state`]: a
    /// convolution history or a DeltaNet state only reflects the latest
    /// position, a ring buffer has dropped old ones) are recomputed: from
    /// the latest checkpoint at or before `len`
    /// ([`TextModel::checkpoint_state`]), else from the start (the state is
    /// reset and the first `len` tokens run again, a prefill of `len`
    /// tokens without logits). Returns `false` when that recomputation
    /// fails (the state is then empty).
    ///
    /// With KV eviction ([`LoadOptions::kv_eviction`]), positions before
    /// the last eviction are no longer all held: truncating before it
    /// resets the state and returns `false` (run the tokens again).
    pub fn truncate_state(&self, state: &mut State<B>, len: usize) -> bool {
        if state.is_stale() {
            self.reset_state(state);
            return true;
        }
        if len >= state.len() {
            return true;
        }
        if state.evicted.is_some_and(|mark| len < mark.position) {
            self.reset_state(state);
            return false;
        }
        state.truncate_media(len);
        if self.has_recurrent_state() {
            let tokens = state.tokens[..len].to_vec();
            // Image and video embeddings survive the reset below: the
            // recomputation splices them in again.
            let media = state.media.clone();
            state.checkpoints.retain(|c| c.len <= len);
            let mut start = 0;
            if let Some(checkpoint) = state.checkpoints.pop() {
                if self.restore_checkpoint(state, &checkpoint) {
                    start = checkpoint.len;
                    // Kept: it still describes the first `start` positions.
                    state.checkpoints.push(checkpoint);
                } else {
                    state.checkpoints.clear();
                }
            }
            if start == 0 {
                self.reset_state(state);
            }
            state.media = media;
            if tokens.len() == start {
                return true;
            }
            let options = ForwardOptions {
                logits: Logits::None,
                hidden_states: Vec::new(),
            };
            return self
                .forward_tensors(state, &tokens[start..], start, &options)
                .is_ok();
        }
        let rows = state.rows_at(len);
        for (layer, layer_state) in self.layers.iter().zip(&mut state.layers) {
            if let LayerState::Attention(cache) = layer_state {
                let ring = layer.mixer.is_recurrent();
                self.backend
                    .kv_truncate(cache, if ring { len } else { rows });
            }
        }
        state.tokens.truncate(len);
        true
    }

    /// Runs `tokens` at positions `start_pos..` and returns the logits of
    /// the last one as a `[1, vocab]` backend tensor, without reading it back.
    ///
    /// `start_pos` must equal `state.len()`: a prefill of N tokens and a
    /// single-token decode step are the same call. If a backend op fails,
    /// the state is reset.
    pub fn forward_tensor(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        self.forward_tensors(state, tokens, start_pos, &ForwardOptions::default())?
            .logits
            .ok_or_else(|| ModelError::State("no logits computed".to_owned()))
    }

    /// Runs `tokens` like [`TextModel::forward_tensor`], returning the
    /// logits and hidden states selected by `options` as backend tensors.
    pub fn forward_tensors(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
        options: &ForwardOptions,
    ) -> Result<ForwardTensors<B>> {
        self.forward_keeping(state, tokens, start_pos, options, None)
    }

    /// [`TextModel::forward_tensors`] for a speculative pass run from
    /// `checkpoint` ([`TextModel::window_checkpoint`]): keeps in it the
    /// inputs of the convolution and Gated DeltaNet state updates, so
    /// that [`TextModel::rewind_window`] runs only those again over the
    /// accepted positions. Models with sliding-window rings keep nothing
    /// (a rewind runs the network again).
    pub(crate) fn forward_window(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
        options: &ForwardOptions,
        checkpoint: Option<&mut StateCheckpoint<B>>,
    ) -> Result<ForwardTensors<B>> {
        let Some(checkpoint) =
            checkpoint.filter(|c| self.replays_windows() && c.len == state.len())
        else {
            return self.forward_tensors(state, tokens, start_pos, options);
        };
        let mut kept = Vec::with_capacity(self.layers.len());
        let out = self.forward_keeping(state, tokens, start_pos, options, Some(&mut kept))?;
        checkpoint.kept = Some((tokens.len(), kept));
        Ok(out)
    }

    fn forward_keeping(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
        options: &ForwardOptions,
        kept: Option<&mut Vec<Option<Replay<B>>>>,
    ) -> Result<ForwardTensors<B>> {
        if tokens.is_empty() {
            return Err(ModelError::State("no tokens to process".to_owned()));
        }
        if state.is_stale() {
            // The weights changed since the caches were filled.
            self.reset_state(state);
        }
        if start_pos != state.len() {
            return Err(ModelError::State(format!(
                "start position {start_pos} does not follow the {} positions in the state",
                state.len()
            )));
        }
        if start_pos + tokens.len() > state.capacity {
            return Err(ModelError::State(format!(
                "{} positions exceed the context length of {}",
                start_pos + tokens.len(),
                state.capacity
            )));
        }
        if let Some(policy) = self.evicting()
            && state.kv_rows() + tokens.len() > policy.budget
        {
            return Err(ModelError::State(format!(
                "{} more positions exceed the KV budget of {} ({} held): make room first (TextModel::make_room), or run them through TextModel::forward_with",
                tokens.len(),
                policy.budget,
                state.kv_rows()
            )));
        }
        if let Some(&index) = options
            .hidden_states
            .iter()
            .find(|&&i| i > self.layers.len())
        {
            return Err(ModelError::State(format!(
                "hidden state {index} requested, the model has {} layers (indices 0..={})",
                self.layers.len(),
                self.layers.len()
            )));
        }
        match self.run_layers(state, tokens, start_pos, options, kept) {
            Ok(out) => {
                state.tokens.extend_from_slice(tokens);
                state.computed += tokens.len();
                Ok(out)
            }
            Err(e) => {
                // Some layers may have consumed the tokens already.
                self.reset_state(state);
                Err(e)
            }
        }
    }

    /// Whether the model has a multi-token prediction head loaded
    /// ([`LoadOptions::mtp`], see [`crate::mtp`]).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// A fresh KV cache for the MTP head, holding up to `capacity`
    /// positions. Fails without a head ([`TextModel::has_mtp`]).
    pub fn new_mtp_state(&self, capacity: usize) -> Result<MtpState<B>> {
        self.mtp_head()?.new_state(&self.backend, capacity)
    }

    fn mtp_head(&self) -> Result<&MtpHead<B>> {
        self.mtp.as_deref().ok_or_else(|| {
            ModelError::State(
                "the model has no multi-token prediction head (load a checkpoint that has one with LoadOptions::mtp)".to_owned(),
            )
        })
    }

    /// The final norm of the residual stream: applied to the hidden states
    /// [`ForwardOptions::hidden_states`] returns at index `num_layers`, it
    /// gives the rows the output projection reads.
    pub fn output_norm(&self, x: &B::Tensor) -> Result<B::Tensor> {
        self.final_norm.forward(&self.backend, x)
    }

    /// Runs the MTP head (see [`crate::mtp`]) over rows `hidden`
    /// (`[n, hidden_size]`, after the final norm: [`TextModel::output_norm`]
    /// of the model's last hidden states, or rows this method returned)
    /// with the embeddings of `next_tokens` (the token after each row's
    /// position), at RoPE positions `positions` (one per row, or three
    /// per row with M-RoPE; [`TextModel::rope_positions`]), the first row
    /// at sequence position `start_pos`. Appends the rows to `state` and
    /// returns the head's output rows (`[n, hidden_size]`, normed), which
    /// [`TextModel::mtp_logits`] projects to the logits of the token after
    /// next.
    pub fn mtp_forward(
        &self,
        state: &mut MtpState<B>,
        hidden: &B::Tensor,
        next_tokens: &[u32],
        positions: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        self.mtp_head()?.forward(
            &self.backend,
            &self.embed_tokens,
            state,
            hidden,
            next_tokens,
            positions,
            start_pos,
        )
    }

    /// The logits (`[n, vocab]`) of rows returned by
    /// [`TextModel::mtp_forward`]: the model's output projection, without
    /// the final norm (the head normed them already).
    pub fn mtp_logits(&self, rows: &B::Tensor) -> Result<B::Tensor> {
        let b = &self.backend;
        match &self.lm_head {
            Some(head) => head.forward(b, rows),
            None => b.matmul(rows, &self.embed_tokens).map_err(backend),
        }
    }

    /// Like [`TextModel::mtp_logits`], over the tokens the head drafts
    /// from: the first [`crate::mtp::DRAFT_VOCAB`] ids (`[n, ids]`; the
    /// whole vocabulary when the projection could not be cut).
    pub fn mtp_draft_logits(&self, rows: &B::Tensor) -> Result<B::Tensor> {
        match self.mtp_head()?.draft_head() {
            Some(head) => self.backend.matmul(rows, head).map_err(backend),
            None => self.mtp_logits(rows),
        }
    }

    /// The RoPE positions of rows `start..start + n` of `state`'s
    /// sequence (positions past its end continue like text), as
    /// [`TextModel::mtp_forward`] takes them.
    pub fn rope_positions(&self, state: &State<B>, start: usize, n: usize) -> Vec<u32> {
        Self::positions(state, start, n)
    }

    /// Whether attention layers rotate with multimodal RoPE (three
    /// position axes).
    pub fn uses_mrope(&self) -> bool {
        self.layers.iter().any(|l| match &l.mixer {
            Mixer::Attention(attn) => attn.rope().axes() > 1,
            _ => false,
        })
    }

    /// Registers the embeddings of a run of image or video tokens ahead of
    /// the forward pass that reaches them: positions `span.start..` of the
    /// sequence then take `span.embeddings` as their input instead of the
    /// embedding matrix's rows (the tokens themselves, the image token id
    /// repeated, are still fed as usual). The span must start at or after
    /// the state's length and after the spans already held.
    pub fn add_media(&self, state: &mut State<B>, span: MediaSpan<B>) -> Result<()> {
        if state.is_stale() {
            self.reset_state(state);
        }
        let shape = self.backend.shape(&span.embeddings);
        let after = state.media.last().map_or(0, MediaSpan::end);
        if span.len == 0
            || span.start < state.len()
            || span.start < after
            || shape != [span.len, self.hidden_size]
            || span
                .positions
                .as_ref()
                .is_some_and(|p| p.len() != 3 * span.len)
        {
            return Err(ModelError::State(format!(
                "media span of {} tokens at {} with embeddings {shape:?} does not fit after {} positions (hidden size {})",
                span.len,
                span.start,
                state.len().max(after),
                self.hidden_size
            )));
        }
        state.media.push(span);
        Ok(())
    }

    /// The position of the text token at `index` of `state`'s sequence:
    /// `index` plus the shifts of the media spans before it.
    fn text_position(state: &State<B>, index: usize) -> i64 {
        index as i64
            + state
                .media
                .iter()
                .filter(|m| m.end() <= index)
                .map(|m| m.delta)
                .sum::<i64>()
    }

    /// RoPE positions of rows `start..start + n`: one per row, or three
    /// per row (axis-major) when a span in the range carries M-RoPE
    /// positions.
    fn positions(state: &State<B>, start: usize, n: usize) -> Vec<u32> {
        let spans: Vec<&MediaSpan<B>> = state
            .media
            .iter()
            .filter(|m| m.start < start + n && m.end() > start)
            .collect();
        let text = |i: usize| Self::text_position(state, i).max(0) as u32;
        if !spans.iter().any(|m| m.positions.is_some()) {
            return (start..start + n).map(text).collect();
        }
        let mut out = vec![0u32; 3 * n];
        for row in 0..n {
            let i = start + row;
            let span = spans.iter().find(|m| m.start <= i && i < m.end());
            for axis in 0..3 {
                out[axis * n + row] = match span.and_then(|m| m.positions.as_ref().map(|p| (m, p)))
                {
                    Some((m, p)) => p[axis * m.len + (i - m.start)],
                    None => text(i),
                };
            }
        }
        out
    }

    /// The input rows of positions `start..start + tokens.len()`: token
    /// embeddings, with the rows of media spans spliced in.
    fn input_embeddings(
        &self,
        state: &State<B>,
        tokens: &[u32],
        start: usize,
    ) -> Result<B::Tensor> {
        let b = &self.backend;
        let end = start + tokens.len();
        let spans: Vec<&MediaSpan<B>> = state
            .media
            .iter()
            .filter(|m| m.start < end && m.end() > start)
            .collect();
        if spans.is_empty() {
            return b.embedding(&self.embed_tokens, tokens).map_err(backend);
        }
        let mut parts = Vec::with_capacity(2 * spans.len() + 1);
        let mut at = start;
        for m in spans {
            let lo = m.start.max(start);
            if lo > at {
                parts.push(
                    b.embedding(&self.embed_tokens, &tokens[at - start..lo - start])
                        .map_err(backend)?,
                );
            }
            let hi = m.end().min(end);
            parts.push(
                b.slice_rows(&m.embeddings, lo - m.start, hi - lo)
                    .map_err(backend)?,
            );
            at = hi;
        }
        if at < end {
            parts.push(
                b.embedding(&self.embed_tokens, &tokens[at - start..])
                    .map_err(backend)?,
            );
        }
        b.concat_rows(&parts).map_err(backend)
    }

    fn run_layers(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
        options: &ForwardOptions,
        mut kept_inputs: Option<&mut Vec<Option<Replay<B>>>>,
    ) -> Result<ForwardTensors<B>> {
        let b = &self.backend;
        let positions = Self::positions(state, start_pos, tokens.len());
        let mut h = self.input_embeddings(state, tokens, start_pos)?;
        // Index 0 is the embedding output, index i the output of layer i - 1.
        let mut kept: Vec<(usize, B::Tensor)> = Vec::new();
        if options.hidden_states.contains(&0) {
            kept.push((0, h.clone()));
        }
        for (i, (layer, layer_state)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            h = match kept_inputs.as_deref_mut() {
                Some(inputs) => {
                    let (out, replay) =
                        layer.forward_keeping(b, &h, layer_state, &positions, start_pos)?;
                    inputs.push(replay);
                    out
                }
                None => layer.forward(b, &h, layer_state, &positions, start_pos)?,
            };
            if options.hidden_states.contains(&(i + 1)) {
                kept.push((i + 1, h.clone()));
            }
        }
        // Return them in the requested order (duplicates included).
        let hidden_states = options
            .hidden_states
            .iter()
            .filter_map(|index| kept.iter().find(|(i, _)| i == index).cloned())
            .collect();

        let rows = match options.logits {
            Logits::None => None,
            // Only the last position's logits are needed.
            Logits::Last => Some(b.slice_rows(&h, tokens.len() - 1, 1).map_err(backend)?),
            Logits::All => Some(h),
        };
        let logits = rows
            .map(|rows| match &self.lm_head {
                Some(head) => head.forward_normed(b, &rows, &self.final_norm),
                None => self.final_norm.forward_matmul(b, &rows, &self.embed_tokens),
            })
            .transpose()?;
        Ok(ForwardTensors {
            logits,
            hidden_states,
        })
    }

    /// Like [`TextModel::forward_tensor`], reading the logits back (and
    /// evicting KV positions on the way, like [`TextModel::forward_with`]).
    pub async fn forward(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        if self.evicting().is_some() {
            let output = self
                .forward_with(state, tokens, start_pos, &ForwardOptions::default())
                .await?;
            return output
                .logits
                .ok_or_else(|| ModelError::State("no logits computed".to_owned()));
        }
        let logits = self.forward_tensor(state, tokens, start_pos)?;
        self.backend.read(&logits).await.map_err(backend)
    }

    /// Like [`TextModel::forward_tensors`], reading the results back.
    ///
    /// With KV eviction ([`LoadOptions::kv_eviction`]), runs the tokens in
    /// pieces that fit the budget, evicting in between
    /// ([`TextModel::make_room`]); the results cover every token as usual.
    pub async fn forward_with(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
        options: &ForwardOptions,
    ) -> Result<ForwardOutput> {
        if self.evicting().is_none() || tokens.is_empty() {
            return self.read_forward(state, tokens, start_pos, options).await;
        }
        let mut output = ForwardOutput {
            logits: None,
            hidden_states: options
                .hidden_states
                .iter()
                .map(|&i| (i, Vec::new()))
                .collect(),
        };
        let mut at = 0;
        while at < tokens.len() {
            let n = self.make_room(state, tokens.len() - at).await?;
            let last = at + n == tokens.len();
            let piece_options = ForwardOptions {
                logits: match options.logits {
                    Logits::Last if !last => Logits::None,
                    logits => logits,
                },
                hidden_states: options.hidden_states.clone(),
            };
            let piece = self
                .read_forward(state, &tokens[at..at + n], start_pos + at, &piece_options)
                .await?;
            if let Some(logits) = piece.logits {
                output.logits.get_or_insert_with(Vec::new).extend(logits);
            }
            for ((_, all), (_, rows)) in output.hidden_states.iter_mut().zip(piece.hidden_states) {
                all.extend(rows);
            }
            at += n;
        }
        Ok(output)
    }

    /// The eviction policy, when some layer evicts (full attention).
    pub(crate) fn evicting(&self) -> Option<KvEviction> {
        self.kv_eviction.filter(|_| {
            self.layers.iter().any(|layer| match &layer.mixer {
                Mixer::Attention(attn) => attn.sliding_window().is_none(),
                _ => false,
            })
        })
    }

    /// With KV eviction ([`LoadOptions::kv_eviction`]), makes room for up
    /// to `tokens` more positions in the full-attention caches of
    /// `state`: when fewer than `min(tokens, step)` positions are free,
    /// evicts down to [`KvEviction::target`] positions first. Returns how
    /// many of the `tokens` fit now (all of them without eviction).
    /// [`TextModel::forward_with`] and generation call it; callers of
    /// [`TextModel::forward_tensors`] call it before each pass.
    pub async fn make_room(&self, state: &mut State<B>, tokens: usize) -> Result<usize> {
        let Some(policy) = self.evicting() else {
            return Ok(tokens);
        };
        if state.is_stale() {
            self.reset_state(state);
        }
        let free = policy.budget.saturating_sub(state.kv_rows());
        if free >= tokens.min(policy.step) {
            return Ok(free.min(tokens));
        }
        if let Err(e) = self.evict(state, &policy).await {
            self.reset_state(state);
            return Err(e);
        }
        Ok(policy.budget.saturating_sub(state.kv_rows()).min(tokens))
    }

    /// Drops positions of every full-attention cache down to the policy's
    /// target: scores every cache first, then reads the scores back (one
    /// submission on a GPU) and keeps what [`KvEviction::select`] picks.
    async fn evict(&self, state: &mut State<B>, policy: &KvEviction) -> Result<()> {
        let (rows, keep) = (state.kv_rows(), policy.target());
        if rows <= keep {
            return Ok(());
        }
        let b = &self.backend;
        let unsupported = || {
            ModelError::State(format!(
                "the {} backend cannot evict KV positions",
                b.name()
            ))
        };
        let mut scored = Vec::new();
        for (i, (layer, layer_state)) in self.layers.iter().zip(&state.layers).enumerate() {
            if let (Mixer::Attention(attn), LayerState::Attention(cache)) =
                (&layer.mixer, layer_state)
                && attn.sliding_window().is_none()
            {
                let scores = match policy.scorer {
                    KvScorer::KeyDiff => b.kv_key_similarity(cache),
                }
                .ok_or_else(unsupported)?
                .map_err(backend)?;
                scored.push((i, attn.num_kv_heads(), b.kv_len(cache), scores));
            }
        }
        for (i, heads, len, scores) in scored {
            let scores = b.read(&scores).await.map_err(backend)?;
            if scores.len() != heads * len {
                return Err(ModelError::State(format!(
                    "{} KV scores for {heads} heads of {len} positions",
                    scores.len()
                )));
            }
            let selected = policy.select(&scores, heads, len, keep);
            if let LayerState::Attention(cache) = &mut state.layers[i] {
                b.kv_retain(cache, &selected)
                    .ok_or_else(unsupported)?
                    .map_err(backend)?;
            }
        }
        let position = state.len();
        state.evicted = Some(EvictionMark {
            position,
            rows: keep,
        });
        // Checkpoints before this point would rewind the caches to
        // positions they no longer hold.
        state.checkpoints.retain(|c| c.len >= position);
        Ok(())
    }

    /// [`TextModel::forward_tensors`], reading the results back.
    async fn read_forward(
        &self,
        state: &mut State<B>,
        tokens: &[u32],
        start_pos: usize,
        options: &ForwardOptions,
    ) -> Result<ForwardOutput> {
        let tensors = self.forward_tensors(state, tokens, start_pos, options)?;
        let logits = match &tensors.logits {
            Some(t) => Some(self.backend.read(t).await.map_err(backend)?),
            None => None,
        };
        let mut hidden_states = Vec::with_capacity(tensors.hidden_states.len());
        for (index, t) in &tensors.hidden_states {
            hidden_states.push((*index, self.backend.read(t).await.map_err(backend)?));
        }
        Ok(ForwardOutput {
            logits,
            hidden_states,
        })
    }
}

async fn load_layer<S: WeightSource, B: Backend>(
    loader: &Loader<'_, S, B>,
    layout: &DecoderLayout,
    text: &TextConfig,
    attention_config: &AttentionConfig,
    prefix: &str,
    layer_type: &LayerType,
) -> Result<DecoderLayer<B>> {
    let names = &layout.attention;
    let mixer = match layer_type {
        LayerType::FullAttention => Mixer::Attention(
            Attention::load(loader, prefix, names, attention_config, &text.rope, None).await?,
        ),
        LayerType::SlidingAttention => Mixer::Attention(
            Attention::load(
                loader,
                prefix,
                names,
                attention_config,
                text.sliding_rope.as_ref().unwrap_or(&text.rope),
                text.sliding_window,
            )
            .await?,
        ),
        LayerType::Conv => {
            Mixer::ShortConv(ShortConv::load(loader, &format!("{prefix}.{}", layout.conv)).await?)
        }
        LayerType::LinearAttention => Mixer::DeltaNet(
            DeltaNet::load(
                loader,
                &format!("{prefix}.{}", layout.linear_attention),
                text.linear_key_head_dim,
                text.norm_eps,
            )
            .await?,
        ),
        other => {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "layer type {other:?} ({prefix})"
            )));
        }
    };
    let norm = |name: &str| {
        let name = format!("{prefix}.{name}.weight");
        async move { RmsNorm::load_with(loader, &name, text.norm_eps, layout.unit_offset_norms).await }
    };
    let (post_mixer_norm, post_mlp_norm) = match &layout.post_norms {
        Some((mixer, mlp)) if loader.has(&format!("{prefix}.{mixer}.weight")) => {
            (Some(norm(mixer).await?), Some(norm(mlp).await?))
        }
        _ => (None, None),
    };
    let mlp = [&layout.mlp[0], &layout.mlp[1], &layout.mlp[2]].map(|n| n.as_ref());
    Ok(DecoderLayer {
        mixer_norm: norm(&layout.mixer_norm).await?,
        mixer,
        post_mixer_norm,
        mlp_norm: norm(&layout.mlp_norm).await?,
        mlp: Mlp::load(loader, prefix, mlp).await?,
        post_mlp_norm,
    })
}
