//! Encoders: text to embeddings, and the hidden states behind them.
//!
//! [`EncoderModel`] loads three families from their Hugging Face
//! checkpoints, on any [`Backend`]:
//!
//! - **BERT** (`model_type: "bert"`, e.g.
//!   `sentence-transformers/all-MiniLM-L6-v2`): absolute positions,
//!   post-norm layers, GELU;
//! - **ModernBERT** (`"modernbert"`, e.g. `jhu-clsp/ettin-encoder-17m`,
//!   `jhu-clsp/mmBERT-small`): RoPE with a base per attention kind, global
//!   layers alternating with local ones over a band of tokens, GeGLU, no
//!   bias;
//! - **static embeddings** (`"model2vec"`, e.g. `minishlab/potion-base-2M`):
//!   a table of token vectors averaged on the host.
//!
//! A text is tokenized with the checkpoint's tokenizer (special tokens
//! added, cut to [`EncoderModel::max_length`]), run through the network
//! with bidirectional attention, and its token vectors pooled and
//! normalized as the repository's sentence-transformers files say
//! ([`SentenceConfig`]: `modules.json`, `1_Pooling/config.json`,
//! `sentence_bert_config.json`), or with mean pooling and no
//! normalization for a plain checkpoint, as sentence-transformers does.
//! [`EmbedOptions`] overrides both per call. Texts are batched: their
//! tokens go through each projection together, and attention stays within
//! each text.
//!
//! Custom heads read the last hidden states, on the backend
//! ([`EncoderModel::forward`]) or on the host
//! ([`EncoderModel::hidden_states`]).

mod bert;
mod decision_head;
mod modernbert;
pub mod pooling;
mod static_model;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::size::clamped;
use webslm_core::{
    FileRecord, ModelConfig, RecordingSource, Tokenizer, WeightFormat, WeightSource,
};
use webslm_ops::{Backend, EncoderAttentionParams};

pub use pooling::{Pooling, SentenceConfig, normalize};

use crate::blocks::{Linear, Loader};
use crate::decision::{
    DecisionInfo, DecisionMode, DecisionOptions, DecisionRequest, DecisionResult, invalid,
};
use crate::error::{ModelError, Result, backend};
use crate::text::LoadOptions;
use bert::Bert;
use decision_head::DecisionHead;
use modernbert::ModernBert;
use static_model::StaticModel;

/// Encoder families, keyed by Hugging Face `model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EncoderArchitecture {
    /// BERT and its descendants with absolute positions (`"bert"`).
    Bert,
    /// ModernBERT, Ettin, mmBERT (`"modernbert"`).
    ModernBert,
    /// model2vec static embeddings (`"model2vec"`).
    StaticEmbedding,
}

impl EncoderArchitecture {
    /// Maps a `model_type` to an encoder family.
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type {
            "bert" => Some(Self::Bert),
            "modernbert" => Some(Self::ModernBert),
            "model2vec" => Some(Self::StaticEmbedding),
            _ => None,
        }
    }

    /// The family's `model_type`.
    pub fn model_type(self) -> &'static str {
        match self {
            Self::Bert => "bert",
            Self::ModernBert => "modernbert",
            Self::StaticEmbedding => "model2vec",
        }
    }
}

/// The `model_type` values [`EncoderModel`] loads.
pub fn supported_encoder_types() -> &'static [&'static str] {
    &["bert", "modernbert", "model2vec"]
}

/// Whether `model_type` is an encoder this build runs.
pub fn is_encoder_type(model_type: &str) -> bool {
    EncoderArchitecture::from_model_type(model_type).is_some()
}

/// Per-call settings of [`EncoderModel::embed`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbedOptions {
    /// The pooling mode (`None`: the repository's, see [`SentenceConfig`]).
    /// Static embeddings only pool with [`Pooling::Mean`].
    pub pooling: Option<Pooling>,
    /// Whether to divide each embedding by its L2 norm (`None`: the
    /// repository's choice).
    pub normalize: Option<bool>,
}

/// Embeddings of a batch of texts.
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    /// The vectors, one after the other (`count * dimensions` values).
    pub data: Vec<f32>,
    /// Values per vector.
    pub dimensions: usize,
    /// Tokens the model read for each text.
    pub tokens: Vec<usize>,
}

impl Embeddings {
    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether there is no vector.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Vector `i`.
    pub fn get(&self, i: usize) -> Option<&[f32]> {
        self.data
            .get(i * self.dimensions..(i + 1) * self.dimensions)
            .filter(|_| i < self.len())
    }

    /// Every vector, in order.
    pub fn vectors(&self) -> impl Iterator<Item = &[f32]> {
        self.data.chunks_exact(self.dimensions.max(1))
    }
}

/// Largest number of tokens run through the network at once by
/// [`EncoderModel::embed`] (texts are batched up to it; a longer text runs
/// alone).
const BATCH_TOKENS: usize = 2048;

enum Network<B: Backend> {
    Bert(Bert<B>),
    ModernBert(ModernBert<B>),
    Static(StaticModel),
}

/// A loaded encoder with its tokenizer and sentence-transformers settings.
pub struct EncoderModel<B: Backend> {
    /// The parsed `config.json`.
    pub config: ModelConfig,
    /// Pooling, normalization and length settings of the repository.
    pub sentence: SentenceConfig,
    /// The files read while loading.
    pub files: Vec<FileRecord>,
    /// The tokenizer, cutting texts to [`EncoderModel::max_length`].
    tokenizer: Tokenizer,
    network: Network<B>,
    decision: Option<Box<DecisionHead<B>>>,
    backend: B,
    architecture: EncoderArchitecture,
    max_length: Option<usize>,
    parameters: u64,
    weight_format: WeightFormat,
}

/// An integer of `config.json`.
pub(crate) fn config_usize(config: &ModelConfig, key: &str) -> Result<usize> {
    config
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .map(clamped)
        .ok_or_else(|| ModelError::Weights(format!("config.json has no integer `{key}`")))
}

/// Positions `0..len` of each segment, end to end.
pub(crate) fn segment_positions(segments: &[usize]) -> Vec<u32> {
    segments.iter().flat_map(|&len| 0..len as u32).collect()
}

/// Bidirectional attention within each segment of consecutive rows (one
/// text each): the rows of one text never see another's.
pub(crate) fn segment_attention<B: Backend>(
    b: &B,
    q: &B::Tensor,
    k: &B::Tensor,
    v: &B::Tensor,
    segments: &[usize],
    params: &EncoderAttentionParams,
) -> Result<B::Tensor> {
    if segments.len() <= 1 {
        return b.encoder_attention(q, k, v, params).map_err(backend);
    }
    let mut outs = Vec::with_capacity(segments.len());
    let mut at = 0;
    for &len in segments {
        let slice = |t: &B::Tensor| b.slice_rows(t, at, len).map_err(backend);
        outs.push(
            b.encoder_attention(&slice(q)?, &slice(k)?, &slice(v)?, params)
                .map_err(backend)?,
        );
        at += len;
    }
    b.concat_rows(&outs).map_err(backend)
}

/// `model_max_length` of `tokenizer_config.json`, when it is a real limit
/// (`transformers` writes a huge number when there is none).
fn tokenizer_max_length(tokenizer_config: Option<&serde_json::Value>) -> Option<usize> {
    let n = tokenizer_config?.get("model_max_length")?.as_f64()?;
    (1.0..1e9).contains(&n).then_some(n as usize)
}

impl<B: Backend> EncoderModel<B> {
    /// Loads an encoder from `source`: `config.json`, `tokenizer.json`,
    /// the optional `tokenizer_config.json` and sentence-transformers
    /// files, and the weights (safetensors), matrices converted to
    /// `options.weight_format` (the embedding table to
    /// `options.embedding_format`). Adapters and the vision option do not
    /// apply.
    pub async fn load<S: WeightSource>(
        source: S,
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
        if options.adapter.is_some() {
            return Err(ModelError::State(
                "LoRA adapters apply to language models, not encoders".to_owned(),
            ));
        }
        let source =
            RecordingSource::new(webslm_core::decision::DecisionSource::open(source).await?);
        let config = ModelConfig::from_slice(&source.read("config.json", None).await?)?;
        let architecture = match EncoderArchitecture::from_model_type(&config.model_type) {
            Some(architecture) => architecture,
            None if crate::speech::is_speech_type(&config.model_type) => {
                return Err(ModelError::UnsupportedTask(format!(
                    "`{}` is a speech recognition model, not an encoder: it has no `embed`",
                    config.model_type
                )));
            }
            None if crate::supported_model_types().contains(&config.model_type.as_str())
                || crate::family::family(&config.model_type).is_some() =>
            {
                return Err(ModelError::UnsupportedTask(format!(
                    "`{}` is a text generation model, not an encoder: it has no `embed`",
                    config.model_type
                )));
            }
            None => {
                return Err(ModelError::UnsupportedArchitecture(
                    config.model_type.clone(),
                ));
            }
        };
        let tokenizer_bytes = source.read("tokenizer.json", None).await?;
        let tokenizer_json: serde_json::Value =
            serde_json::from_slice(&tokenizer_bytes).map_err(|e| {
                ModelError::Core(webslm_core::Error::InvalidFile {
                    file: "tokenizer.json".to_owned(),
                    reason: e.to_string(),
                })
            })?;
        let tokenizer = Tokenizer::from_bytes(&tokenizer_bytes)?;
        let tokenizer_config = webslm_core::source::read_optional(&source, "tokenizer_config.json")
            .await?
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        let sentence = SentenceConfig::read(&source).await?;
        let checkpoint = Checkpoint::open(&source).await?;
        let parameters = checkpoint.num_parameters();
        let loader = Loader {
            checkpoint: &checkpoint,
            backend: &backend,
            format: options.weight_format,
            transform: options.transform.as_deref(),
            cache: options.weight_cache.as_deref(),
        };
        let embedding_format = crate::memory::embedding_format(options);
        let (network, max_positions) = match architecture {
            EncoderArchitecture::Bert => {
                let bert = Bert::load(&config, &loader, embedding_format).await?;
                let max = bert.max_positions();
                (Network::Bert(bert), Some(max))
            }
            EncoderArchitecture::ModernBert => {
                let model = ModernBert::load(&config, &loader, embedding_format).await?;
                let max = model.max_positions();
                (Network::ModernBert(model), Some(max))
            }
            EncoderArchitecture::StaticEmbedding => (
                Network::Static(
                    StaticModel::load(&config, &checkpoint, &tokenizer, &tokenizer_json).await?,
                ),
                None,
            ),
        };
        let decision = match &network {
            Network::ModernBert(model) => {
                DecisionHead::load(
                    &config,
                    &loader,
                    &tokenizer,
                    tokenizer_config.as_ref(),
                    model.hidden_size(),
                )
                .await?
            }
            _ if config.get("decision").is_some() => {
                return Err(ModelError::Weights(
                    "decision head requires ModernBERT".into(),
                ));
            }
            _ => None,
        };
        let weight_format = loader.stored_format();
        drop(checkpoint);
        // sentence-transformers' rule: `max_seq_length`, else the
        // tokenizer's limit; never more than the model's positions.
        let max_length = match &network {
            Network::Static(model) => model.max_length,
            _ => {
                let limit = sentence
                    .max_seq_length
                    .or_else(|| tokenizer_max_length(tokenizer_config.as_ref()));
                match (limit, max_positions) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                }
            }
        };
        // Static models cut texts themselves (see `StaticModel`); the
        // others read at most `max_length` tokens, markers included.
        let tokenizer = match &network {
            Network::Static(_) => tokenizer.with_truncation(None)?,
            _ => tokenizer.with_truncation(max_length)?,
        };
        backend.synchronize().await.map_err(crate::error::backend)?;
        Ok(Self {
            config,
            sentence,
            files: source.records(),
            tokenizer,
            network,
            decision: decision.map(Box::new),
            backend,
            architecture,
            max_length,
            parameters,
            weight_format,
        })
    }

    /// The backend the network runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The family.
    pub fn architecture(&self) -> EncoderArchitecture {
        self.architecture
    }

    /// The tokenizer (it cuts texts to [`EncoderModel::max_length`]).
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Width of the hidden states (and of a token vector for static
    /// embeddings).
    pub fn hidden_size(&self) -> usize {
        match &self.network {
            Network::Bert(m) => m.hidden_size(),
            Network::ModernBert(m) => m.hidden_size(),
            Network::Static(m) => m.dim(),
        }
    }

    /// Values per embedding with the repository's pooling (several pooling
    /// modes are concatenated).
    pub fn dimensions(&self) -> usize {
        match &self.network {
            Network::Static(m) => m.dim(),
            _ => self.hidden_size() * self.sentence.pooling.len().max(1),
        }
    }

    /// Largest number of tokens read from a text (`None`: no limit). Longer
    /// texts are cut.
    pub fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// Number of layers (0 for static embeddings).
    pub fn num_layers(&self) -> usize {
        let head_linears = self
            .decision
            .as_ref()
            .map_or(0, |head| head.linears().len());
        (self.linears().len() - head_linears) / 4
    }

    /// Values in the checkpoint's tensors.
    pub fn num_parameters(&self) -> u64 {
        self.parameters
    }

    /// Format the weight matrices are stored in.
    pub fn weight_format(&self) -> WeightFormat {
        self.weight_format
    }

    /// Whether embeddings are L2-normalized unless a call says otherwise.
    pub fn normalizes(&self) -> bool {
        match &self.network {
            Network::Static(m) => m.normalize,
            _ => self.sentence.normalize,
        }
    }

    /// Every linear layer (none for static embeddings).
    pub fn linears(&self) -> Vec<&Linear<B>> {
        let mut linears = match &self.network {
            Network::Bert(m) => m.linears(),
            Network::ModernBert(m) => m.linears(),
            Network::Static(_) => Vec::new(),
        };
        if let Some(head) = &self.decision {
            linears.extend(head.linears());
        }
        linears
    }

    /// The decision capability, when present in the checkpoint metadata.
    pub fn decision_info(&self) -> Option<&DecisionInfo> {
        self.decision.as_deref().map(DecisionHead::info)
    }

    /// Batch questions through the encoder, and evaluate the head once per type.
    pub async fn decide(
        &self,
        request: &DecisionRequest,
        options: &DecisionOptions,
    ) -> Result<Vec<DecisionResult>> {
        if options.mode != DecisionMode::Head {
            return Err(invalid("lm-scoring requires a causal language model"));
        }
        let head = self
            .decision
            .as_ref()
            .ok_or_else(|| invalid("the encoder has no decision head"))?;
        let prompts = head.prepare(&self.tokenizer, request, self.max_length)?;
        let ids = prompts.iter().map(|p| p.ids.clone()).collect::<Vec<_>>();
        let hidden = self.forward(&ids)?;
        head.decide(&self.backend, &hidden, &prompts).await
    }

    /// The token ids the model reads for `text`: special tokens added, cut
    /// to [`EncoderModel::max_length`] (static embeddings: model2vec's
    /// rules, no special tokens, unknown tokens skipped).
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        match &self.network {
            Network::Static(model) => {
                Ok(model.pooled_tokens(&self.tokenizer.encode(model.truncate(text), false)?))
            }
            _ => Ok(self.tokenizer.encode(text, true)?),
        }
    }

    /// The last hidden states of several token sequences, run together:
    /// a `[total tokens, hidden_size]` tensor on the backend, the rows of
    /// each sequence in order. Static embeddings give the token vectors.
    pub fn forward(&self, sequences: &[Vec<u32>]) -> Result<B::Tensor> {
        let segments: Vec<usize> = sequences.iter().map(Vec::len).collect();
        if segments.contains(&0) {
            return Err(ModelError::State("an empty token sequence".to_owned()));
        }
        let ids: Vec<u32> = sequences.concat();
        let b = &self.backend;
        match &self.network {
            Network::Bert(m) => m.forward(b, &ids, &segments),
            Network::ModernBert(m) => m.forward(b, &ids, &segments),
            Network::Static(m) => b
                .tensor(&m.vectors(&ids)?, [ids.len(), m.dim()])
                .map_err(backend),
        }
    }

    /// The last hidden states of each sequence on the host, `len *
    /// hidden_size` values each (see [`EncoderModel::forward`]).
    pub async fn hidden_states(&self, sequences: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let dim = self.hidden_size();
        let mut out = Vec::with_capacity(sequences.len());
        for batch in batches(sequences) {
            if let Network::Static(m) = &self.network {
                for ids in batch {
                    out.push(m.vectors(ids)?);
                }
                continue;
            }
            let tensor = self.forward(batch)?;
            let values = self.backend.read(&tensor).await.map_err(backend)?;
            let mut at = 0;
            for ids in batch {
                out.push(values[at * dim..(at + ids.len()) * dim].to_vec());
                at += ids.len();
            }
        }
        Ok(out)
    }

    /// Embeds `texts`: tokenized, run through the network, pooled and
    /// normalized (see [`EmbedOptions`]).
    pub async fn embed<T: AsRef<str>>(
        &self,
        texts: &[T],
        options: &EmbedOptions,
    ) -> Result<Embeddings> {
        let sequences = texts
            .iter()
            .map(|t| self.tokenize(t.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        self.embed_tokens(&sequences, options).await
    }

    /// Embeds token sequences as [`EncoderModel::tokenize`] gives them.
    pub async fn embed_tokens(
        &self,
        sequences: &[Vec<u32>],
        options: &EmbedOptions,
    ) -> Result<Embeddings> {
        let normalize = options.normalize.unwrap_or_else(|| self.normalizes());
        let modes = match (options.pooling, &self.network) {
            (Some(Pooling::Mean) | None, Network::Static(_)) => vec![Pooling::Mean],
            (Some(other), Network::Static(_)) => {
                return Err(ModelError::State(format!(
                    "static embeddings pool with `mean`, not `{other}`"
                )));
            }
            (Some(mode), _) => vec![mode],
            (None, _) => self.sentence.pooling.clone(),
        };
        let hidden = self.hidden_size();
        let dimensions = hidden * modes.len();
        let mut data = vec![0f32; sequences.len() * dimensions];
        let tokens: Vec<usize> = sequences.iter().map(Vec::len).collect();
        // Static embeddings of a text without tokens are zeros; the
        // transformers always read at least their markers.
        let (empty, filled): (Vec<_>, Vec<_>) = sequences
            .iter()
            .enumerate()
            .partition(|(_, ids)| ids.is_empty());
        if !empty.is_empty() && !matches!(self.network, Network::Static(_)) {
            return Err(ModelError::State("an empty token sequence".to_owned()));
        }
        let filled: Vec<(usize, Vec<u32>)> = filled
            .into_iter()
            .map(|(i, ids)| (i, ids.clone()))
            .collect();
        let ordered: Vec<Vec<u32>> = filled.iter().map(|(_, ids)| ids.clone()).collect();
        let mut rows = filled.iter();
        // Pooled batch by batch: the hidden states of every text together
        // would take gigabytes.
        for batch in batches(&ordered) {
            let states = self.hidden_states(batch).await?;
            for (state, (i, _)) in states.iter().zip(rows.by_ref()) {
                let out = &mut data[i * dimensions..(i + 1) * dimensions];
                for (mode, part) in modes.iter().zip(out.chunks_exact_mut(hidden)) {
                    mode.apply(state, hidden, part);
                }
                if normalize {
                    pooling::normalize(out);
                }
            }
        }
        Ok(Embeddings {
            data,
            dimensions,
            tokens,
        })
    }
}

/// Consecutive runs of sequences of at most [`BATCH_TOKENS`] tokens
/// together (a longer sequence alone).
fn batches(sequences: &[Vec<u32>]) -> Vec<&[Vec<u32>]> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut tokens = 0;
    for (i, ids) in sequences.iter().enumerate() {
        if i > start && tokens + ids.len() > BATCH_TOKENS {
            out.push(&sequences[start..i]);
            start = i;
            tokens = 0;
        }
        tokens += ids.len();
    }
    if start < sequences.len() {
        out.push(&sequences[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_split_on_token_count() {
        let seqs: Vec<Vec<u32>> = [1000, 1000, 100, 3000, 5]
            .iter()
            .map(|&n| vec![0; n])
            .collect();
        let sizes: Vec<usize> = batches(&seqs).iter().map(|b| b.len()).collect();
        assert_eq!(sizes, [2, 1, 1, 1]);
        assert!(batches(&[]).is_empty());
        assert_eq!(segment_positions(&[2, 3]), [0, 1, 0, 1, 2]);
        assert!(is_encoder_type("bert") && is_encoder_type("model2vec"));
        assert!(!is_encoder_type("llama"));
        for t in supported_encoder_types() {
            assert_eq!(
                EncoderArchitecture::from_model_type(t).map(|a| a.model_type()),
                Some(*t)
            );
        }
        assert_eq!(
            tokenizer_max_length(Some(&serde_json::json!({"model_max_length": 512}))),
            Some(512)
        );
        assert_eq!(
            tokenizer_max_length(Some(&serde_json::json!({"model_max_length": 1e30}))),
            None
        );
    }
}
