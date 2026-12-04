//! The multi-token prediction (MTP) head of Qwen3.5 checkpoints, used as a
//! speculative drafter ([`Speculative::Mtp`](crate::Speculative::Mtp)).
//!
//! Qwen3.5 checkpoints ship one extra decoder layer under `mtp.*`
//! (`text_config.mtp_num_hidden_layers`) trained to predict the token
//! after next. For position `p` it reads the model's last hidden state at
//! `p` (after the final norm, the input of the output projection) and the
//! embedding of the token at `p + 1`:
//!
//! ```text
//! x   = fc([pre_fc_norm_embedding(embed(t[p + 1])), pre_fc_norm_hidden(h[p])])
//! out = norm(layer(x))       // a full-attention decoder layer, RoPE position p
//! logits = lm_head(out)      // the model's (tied) output projection
//! ```
//!
//! and `logits` predict `t[p + 2]`. The layer has its own KV cache
//! ([`MtpState`]), filled with every position whose hidden state the model
//! computed, so the head attends to the context like the model does.
//! Drafting more than one token feeds `out` back as the next position's
//! hidden state, with the drafted token's embedding.
//!
//! This follows vLLM's `Qwen3_5MultiTokenPredictor`
//! (`vllm/model_executor/models/qwen3_5_mtp.py`, Apache-2.0): the
//! embedding comes first in the concatenation, the norms are Qwen3.5's
//! zero-centered ones (`1 + w`), and the embeddings and output projection
//! are the model's own (`mtp_use_dedicated_embeddings: false`).
//!
//! The head is loaded only when asked ([`LoadOptions::mtp`]): about 20M
//! parameters on Qwen3.5-0.8B (22 MB in `Q8_0`), a copy of the first
//! [`DRAFT_VOCAB`] rows of the output projection it drafts over (36 MB in
//! `Q8_0`), and its KV cache (one full-attention layer: 4 KB per position
//! in f32, 16 MB for 4096 positions).
//!
//! [`LoadOptions::mtp`]: crate::LoadOptions::mtp

use webslm_core::{HostWeight, WeightData, WeightSource};
use webslm_ops::{Backend, KvCacheOptions};

use crate::blocks::{DecoderLayer, LayerState, Linear, Loader, RmsNorm};
use crate::error::{ModelError, Result, backend};
use crate::text::{State, TextModel};

/// Name of the head's input projection in a checkpoint: its presence says
/// the checkpoint has an MTP head.
pub(crate) const MTP_FC: &str = "mtp.fc.weight";

/// The prefix of the head's decoder layer.
pub(crate) const MTP_LAYER: &str = "mtp.layers.0";

/// Tokens the head drafts from: the first ids of the vocabulary.
///
/// The output projection is most of the cost of a draft step (Qwen3.5's
/// 248,320 rows are a quarter of the 0.8B model's weights), but byte-level
/// BPE vocabularies number tokens in merge order, roughly by frequency:
/// the first 32,768 ids cover about 93% of the tokens of English prose
/// and code. Drafting over them cuts a draft step about fourfold; a token
/// past them is never drafted, which only costs a rejected draft (the
/// model still verifies every token).
pub const DRAFT_VOCAB: usize = 32_768;

/// The first `rows` rows of a weight matrix (row-major formats), or
/// `None` when it has no more rows than that.
pub(crate) fn leading_rows(weight: &HostWeight, rows: usize) -> Option<HostWeight> {
    if rows >= weight.rows || weight.rows == 0 {
        return None;
    }
    fn head<T: Clone>(values: &[T], all: usize, rows: usize) -> Option<Vec<T>> {
        values
            .len()
            .is_multiple_of(all)
            .then(|| values[..values.len() / all * rows].to_vec())
    }
    let all = weight.rows;
    let data = match &weight.data {
        WeightData::F32(v) => WeightData::F32(head(v, all, rows)?),
        WeightData::F16(v) => WeightData::F16(head(v, all, rows)?),
        WeightData::BF16(v) => WeightData::BF16(head(v, all, rows)?),
        WeightData::Q8_0(v) => WeightData::Q8_0(head(v, all, rows)?),
        WeightData::Q4_0(v) => WeightData::Q4_0(head(v, all, rows)?),
        WeightData::Q4_1(v) => WeightData::Q4_1(head(v, all, rows)?),
        WeightData::Q4_K(v) => WeightData::Q4_K(head(v, all, rows)?),
        // Blocks interleave rows.
        WeightData::Q4_0_16(_) => return None,
    };
    Some(HostWeight {
        rows,
        cols: weight.cols,
        data,
    })
}

/// The loaded MTP head (see the [module docs](self)).
pub(crate) struct MtpHead<B: Backend> {
    pre_fc_norm_embedding: RmsNorm<B>,
    pre_fc_norm_hidden: RmsNorm<B>,
    fc: Linear<B>,
    layer: DecoderLayer<B>,
    norm: RmsNorm<B>,
    /// The head's own embeddings, when the checkpoint has them
    /// (`mtp_use_dedicated_embeddings`); else the model's are used.
    embed_tokens: Option<B::Weight>,
    /// The leading [`DRAFT_VOCAB`] rows of the output projection.
    draft_head: Option<B::Weight>,
}

impl<B: Backend> MtpHead<B> {
    /// Loads the head around `layer` (already loaded from [`MTP_LAYER`]).
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        embedding_loader: &Loader<'_, S, B>,
        layer: DecoderLayer<B>,
        draft_head: Option<B::Weight>,
        hidden_size: usize,
        eps: f64,
        unit_offset: bool,
    ) -> Result<Self> {
        let norm = |name: &'static str| async move {
            RmsNorm::load_with(loader, &format!("mtp.{name}.weight"), eps, unit_offset).await
        };
        let fc = Linear::load(loader, "mtp.fc").await?;
        if fc.in_features() != 2 * hidden_size || fc.out_features() != hidden_size {
            return Err(ModelError::Weights(format!(
                "`{MTP_FC}` maps {} inputs to {}, expected {} to {hidden_size}",
                fc.in_features(),
                fc.out_features(),
                2 * hidden_size
            )));
        }
        let embed_name = "mtp.embed_tokens.weight";
        let embed_tokens = if loader.has(embed_name) {
            Some(embedding_loader.weight(embed_name).await?)
        } else {
            None
        };
        Ok(Self {
            pre_fc_norm_embedding: norm("pre_fc_norm_embedding").await?,
            pre_fc_norm_hidden: norm("pre_fc_norm_hidden").await?,
            fc,
            layer,
            norm: norm("norm").await?,
            embed_tokens,
            draft_head,
        })
    }

    /// The output projection over the tokens drafted from, when it was cut
    /// to [`DRAFT_VOCAB`] rows.
    pub(crate) fn draft_head(&self) -> Option<&B::Weight> {
        self.draft_head.as_ref()
    }

    /// A fresh KV cache for the head, holding up to `capacity` positions.
    pub(crate) fn new_state(&self, b: &B, capacity: usize) -> Result<MtpState<B>> {
        Ok(MtpState {
            layer: self
                .layer
                .new_state_with(b, capacity, capacity, &KvCacheOptions::default())?,
            positions: Vec::new(),
            capacity,
        })
    }

    /// Runs rows of hidden states and the embeddings of the next tokens
    /// through the head (see the [module docs](self)), appending their
    /// keys and values to `state`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        b: &B,
        embed_tokens: &B::Weight,
        state: &mut MtpState<B>,
        hidden: &B::Tensor,
        next_tokens: &[u32],
        positions: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        let rows = next_tokens.len();
        if rows == 0 || b.shape(hidden)[0] != rows {
            return Err(ModelError::State(format!(
                "the MTP head got {} hidden rows for {rows} tokens",
                b.shape(hidden)[0]
            )));
        }
        if state.positions.len() + rows > state.capacity {
            return Err(ModelError::State(format!(
                "{} more positions exceed the {} of the MTP cache",
                rows, state.capacity
            )));
        }
        if state.positions.last().is_some_and(|&p| p >= start_pos) {
            return Err(ModelError::State(format!(
                "MTP position {start_pos} does not follow the cached ones"
            )));
        }
        let table = self.embed_tokens.as_ref().unwrap_or(embed_tokens);
        let embedded = b.embedding(table, next_tokens).map_err(backend)?;
        let embedded = self.pre_fc_norm_embedding.forward(b, &embedded)?;
        let hidden = self.pre_fc_norm_hidden.forward(b, hidden)?;
        let x = b.concat_cols(&[embedded, hidden]).map_err(backend)?;
        let x = self.fc.forward(b, &x)?;
        let out = self
            .layer
            .forward(b, &x, &mut state.layer, positions, start_pos)?;
        state.positions.extend(start_pos..start_pos + rows);
        self.norm.forward(b, &out)
    }
}

/// The KV cache of an MTP head ([`TextModel::new_mtp_state`]): the
/// positions run through it, in order (not necessarily contiguous: the
/// head attends to whatever positions it was given).
///
/// [`TextModel::new_mtp_state`]: crate::TextModel::new_mtp_state
pub struct MtpState<B: Backend> {
    layer: LayerState<B>,
    positions: Vec<usize>,
    capacity: usize,
}

impl<B: Backend> MtpState<B> {
    /// Rows held.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether no row is held.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Most rows the cache holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The sequence position of each row, ascending.
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// Keeps the first `rows` rows.
    pub fn truncate(&mut self, b: &B, rows: usize) {
        if rows >= self.positions.len() {
            return;
        }
        if let LayerState::Attention(cache) = &mut self.layer {
            b.kv_truncate(cache, rows);
        }
        self.positions.truncate(rows);
    }

    /// Drops the rows of positions `position` and later.
    pub fn truncate_positions(&mut self, b: &B, position: usize) {
        let rows = self.positions.partition_point(|&p| p < position);
        self.truncate(b, rows);
    }
}

/// The MTP drafter of one generation ([`Speculative::Mtp`]): the head's
/// cache, and the model's hidden states not yet run through it.
///
/// Every forward pass of the model during the generation hands its last
/// hidden states over ([`MtpDrafter::push`]); drafting first runs them
/// through the head (each with the token that followed it), which fills
/// the head's cache and drafts the first token from the last one, then
/// feeds the head's own output back for the next drafts. Drafted rows are
/// dropped from the cache afterwards: the verification pass gives the
/// model's hidden states for those positions, which replace them.
///
/// [`Speculative::Mtp`]: crate::Speculative::Mtp
pub(crate) struct MtpDrafter<B: Backend> {
    state: MtpState<B>,
    /// Hidden states after the final norm, contiguous: the position of
    /// each piece's first row, and the rows.
    pending: Vec<(usize, B::Tensor)>,
    /// The position after the last pending row.
    pending_end: usize,
}

impl<B: Backend> MtpDrafter<B> {
    /// A drafter whose head attends to up to `capacity` positions.
    pub(crate) fn new(model: &TextModel<B>, capacity: usize) -> Result<Self> {
        Ok(Self {
            state: model.new_mtp_state(capacity)?,
            pending: Vec::new(),
            pending_end: 0,
        })
    }

    /// Rows held, pending ones excluded.
    fn pending_rows(&self) -> usize {
        self.pending
            .first()
            .map_or(0, |&(start, _)| self.pending_end - start)
    }

    /// Records the model's last hidden states (before the final norm, as
    /// [`ForwardOptions::hidden_states`](crate::ForwardOptions::hidden_states)
    /// returns them) of positions `start..`. Rows that do not follow the
    /// pending ones replace them.
    pub(crate) fn push(
        &mut self,
        model: &TextModel<B>,
        start: usize,
        hidden: &B::Tensor,
    ) -> Result<()> {
        let b = model.backend();
        let rows = b.shape(hidden)[0];
        if rows == 0 {
            return Ok(());
        }
        if self.pending_end != start {
            self.pending.clear();
        }
        self.pending.push((start, model.output_norm(hidden)?));
        self.pending_end = start + rows;
        // Keep at most what the head's cache holds.
        while self.pending.len() > 1 && self.pending_rows() > self.state.capacity() {
            self.pending.remove(0);
        }
        Ok(())
    }

    /// Forgets what follows position `len` (the sequence was rewound to
    /// `len` positions).
    pub(crate) fn rewind(&mut self, b: &B, len: usize) -> Result<()> {
        self.pending.retain(|&(start, _)| start < len);
        if let Some((start, rows)) = self.pending.last_mut()
            && self.pending_end > len
        {
            *rows = b.slice_rows(rows, 0, len - *start).map_err(backend)?;
        }
        self.pending_end = self.pending_end.min(len);
        // A row of position `p` read the token at `p + 1`.
        self.state.truncate_positions(b, len.saturating_sub(1));
        Ok(())
    }

    /// Forgets everything (the positions of the sequence changed).
    pub(crate) fn reset(&mut self, b: &B) {
        self.pending.clear();
        self.pending_end = 0;
        self.state.truncate(b, 0);
    }

    /// Drafts up to `max` tokens after `next`, the token that follows the
    /// `state.len()` positions of `state`, each with the head's
    /// probability. Stops after a token for which `stop` holds, or once
    /// `more`, given the product of the probabilities so far, says so.
    /// Drafts nothing when the hidden state of the last position is
    /// missing (the last pass ran without handing it over).
    pub(crate) async fn draft(
        &mut self,
        model: &TextModel<B>,
        state: &State<B>,
        next: u32,
        max: usize,
        stop: impl Fn(u32) -> bool,
        more: impl Fn(f64) -> bool,
    ) -> Result<Vec<(u32, f32)>> {
        let len = state.len();
        if max == 0 || self.pending.is_empty() || self.pending_end != len {
            return Ok(Vec::new());
        }
        let b = model.backend();
        let capacity = self.state.capacity();
        if max >= capacity {
            return Ok(Vec::new());
        }
        // Rows beyond what the cache can hold with the drafts: the oldest
        // are skipped, and a full cache starts over.
        let mut start = self.pending[0].0;
        let mut rows = if self.pending.len() == 1 {
            self.pending[0].1.clone()
        } else {
            let parts: Vec<B::Tensor> = self.pending.iter().map(|(_, t)| t.clone()).collect();
            b.concat_rows(&parts).map_err(backend)?
        };
        self.pending.clear();
        let room = capacity - max;
        if len - start > room {
            let skip = len - start - room;
            rows = b.slice_rows(&rows, skip, room).map_err(backend)?;
            start += skip;
        }
        self.state.truncate_positions(b, start);
        if self.state.len() + (len - start) + max > capacity {
            self.state.truncate(b, 0);
        }
        let n = len - start;
        let tokens = state.tokens();
        let next_tokens: Vec<u32> = (start..len)
            .map(|p| if p + 1 < len { tokens[p + 1] } else { next })
            .collect();
        let positions = model.rope_positions(state, start, n);
        let out = model.mtp_forward(&mut self.state, &rows, &next_tokens, &positions, start)?;
        let committed = self.state.len();
        let mut last = if n > 1 {
            b.slice_rows(&out, n - 1, 1).map_err(backend)?
        } else {
            out
        };
        let mut drafts = Vec::with_capacity(max);
        let mut all = 1.0;
        while drafts.len() < max {
            // The head's probability of its best token, over the tokens it
            // drafts from.
            let logits = model.mtp_draft_logits(&last)?;
            let probs = b.softmax(&logits).map_err(backend)?;
            let top = b.top_k(&probs, 1).await.map_err(backend)?;
            let Some(&(token, p)) = top.first().and_then(|row| row.first()) else {
                break;
            };
            drafts.push((token, p));
            all *= f64::from(p);
            if drafts.len() == max || stop(token) || !more(all) {
                break;
            }
            // The head's output stands in for the model's hidden state at
            // the drafted position.
            let at = len + drafts.len() - 1;
            let positions = model.rope_positions(state, at, 1);
            last = model.mtp_forward(&mut self.state, &last, &[token], &positions, at)?;
        }
        self.state.truncate(b, committed);
        Ok(drafts)
    }
}
