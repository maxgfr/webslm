//! Static embeddings (`model_type: "model2vec"`, Minish Lab's model2vec,
//! e.g. `minishlab/potion-base-2M`): one vector per token, a text is the
//! mean of its tokens' vectors. Computed on the host: a table lookup and a
//! sum gain nothing from a GPU.
//!
//! The rules are model2vec's (its Rust backend, `model2vec-rs` 0.5, which
//! `model2vec` 0.11 calls): the text is first cut to `max_length` times the
//! median byte length of the vocabulary's tokens (in characters), tokenized
//! without special tokens, its first `max_length` tokens kept, the unknown
//! token skipped; each token's vector is scaled by its weight (`weights`,
//! when the file has them) and read through `mapping` (vocabulary
//! quantization, when it has one); the sum is divided by the token count
//! and, when `normalize`, by its L2 norm.

use webslm_core::checkpoint::Checkpoint;
use webslm_core::size::clamped;
use webslm_core::{ModelConfig, Tokenizer, WeightSource};

use crate::error::{ModelError, Result};

/// model2vec's `max_length` when `config.json` has none.
const DEFAULT_MAX_LENGTH: usize = 512;

/// A static embedding table.
pub(crate) struct StaticModel {
    table: Vec<f32>,
    dim: usize,
    /// Per-token scale.
    weights: Option<Vec<f32>>,
    /// Token id to table row.
    mapping: Option<Vec<usize>>,
    unk: Option<u32>,
    /// Median byte length of the vocabulary's tokens.
    median_token_length: usize,
    /// Largest token count of a text (`None`: no limit).
    pub(crate) max_length: Option<usize>,
    /// Whether embeddings are L2-normalized by default.
    pub(crate) normalize: bool,
}

/// The id of the unknown token of a `tokenizer.json` model: `unk_token`
/// (WordPiece, WordLevel, BPE) or `unk_id` (Unigram).
fn unk_token_id(tokenizer_json: &serde_json::Value, tokenizer: &Tokenizer) -> Option<u32> {
    let model = tokenizer_json.get("model")?;
    if let Some(id) = model.get("unk_id").and_then(serde_json::Value::as_u64) {
        return u32::try_from(id).ok();
    }
    tokenizer.token_to_id(model.get("unk_token")?.as_str()?)
}

impl StaticModel {
    pub(crate) async fn load<S: WeightSource>(
        config: &ModelConfig,
        checkpoint: &Checkpoint<S>,
        tokenizer: &Tokenizer,
        tokenizer_json: &serde_json::Value,
    ) -> Result<Self> {
        let name = ["embeddings", "0", "embedding.weight"]
            .into_iter()
            .find(|n| checkpoint.contains(n))
            .ok_or_else(|| ModelError::Weights("no `embeddings` tensor".to_owned()))?;
        let shape = checkpoint.require(name)?.shape.clone();
        let [rows, dim] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected 2-D"
            )));
        };
        if dim == 0 {
            return Err(ModelError::Weights(format!("`{name}` is empty")));
        }
        let table = checkpoint.read_f32(name).await?;
        let weights = if checkpoint.contains("weights") {
            Some(checkpoint.read_f32("weights").await?)
        } else {
            None
        };
        let mapping = if checkpoint.contains("mapping") {
            let values = checkpoint.read_f32("mapping").await?;
            let mapping: Vec<usize> = values.iter().map(|&v| v as usize).collect();
            if let Some(&bad) = mapping.iter().find(|&&row| row >= rows) {
                return Err(ModelError::Weights(format!(
                    "`mapping` points at row {bad} of {rows}"
                )));
            }
            Some(mapping)
        } else {
            None
        };
        let vocab = tokenizer.inner().get_vocab(false);
        let mut lengths: Vec<usize> = vocab.keys().map(String::len).collect();
        lengths.sort_unstable();
        let median_token_length = lengths.get(lengths.len() / 2).copied().unwrap_or(1);
        let max_length = match config.get("max_length") {
            None => Some(DEFAULT_MAX_LENGTH),
            Some(serde_json::Value::Null) => None,
            Some(value) => Some(clamped(value.as_u64().ok_or_else(|| {
                ModelError::Weights(format!("config.json: invalid max_length {value}"))
            })?)),
        };
        let normalize = config
            .get("normalize")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let model = Self {
            table,
            dim,
            weights,
            mapping,
            unk: unk_token_id(tokenizer_json, tokenizer),
            median_token_length,
            max_length,
            normalize,
        };
        // Every token of the vocabulary must have a row.
        let tokens = vocab.values().max().map_or(0, |&id| u64::from(id) + 1);
        if model.mapping.is_none() && tokens > rows as u64 {
            return Err(ModelError::Weights(format!(
                "{rows} vectors for a vocabulary of {tokens} tokens"
            )));
        }
        Ok(model)
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// The text model2vec reads: cut to `max_length` times the median
    /// token length, in characters.
    pub(crate) fn truncate<'t>(&self, text: &'t str) -> &'t str {
        match self.max_length {
            Some(max) => text
                .char_indices()
                .nth(max.saturating_mul(self.median_token_length))
                .map_or(text, |(at, _)| &text[..at]),
            None => text,
        }
    }

    /// The tokens pooled into an embedding: the first `max_length`, minus
    /// the unknown token.
    pub(crate) fn pooled_tokens(&self, ids: &[u32]) -> Vec<u32> {
        let kept = self.max_length.map_or(ids.len(), |max| max.min(ids.len()));
        ids[..kept]
            .iter()
            .copied()
            .filter(|&id| Some(id) != self.unk)
            .collect()
    }

    /// The vector of token `id` (scaled by its weight).
    fn vector(&self, id: u32, out: &mut [f32]) -> Result<()> {
        let token = id as usize;
        let row = match &self.mapping {
            Some(mapping) => mapping.get(token).copied(),
            None => Some(token),
        }
        .filter(|&row| row < self.table.len() / self.dim)
        .ok_or_else(|| ModelError::State(format!("token {id} has no vector")))?;
        let scale = match &self.weights {
            Some(weights) => *weights
                .get(token)
                .ok_or_else(|| ModelError::State(format!("token {id} has no weight")))?,
            None => 1.0,
        };
        for (o, &v) in out
            .iter_mut()
            .zip(&self.table[row * self.dim..(row + 1) * self.dim])
        {
            *o = scale * v;
        }
        Ok(())
    }

    /// The vectors of `ids`, one row each.
    pub(crate) fn vectors(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; ids.len() * self.dim];
        for (id, row) in ids.iter().zip(out.chunks_exact_mut(self.dim)) {
            self.vector(*id, row)?;
        }
        Ok(out)
    }
}
