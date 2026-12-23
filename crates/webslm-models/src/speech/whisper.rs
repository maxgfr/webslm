//! The Whisper network (`model_type: "whisper"`): an audio encoder and a
//! text decoder.
//!
//! - **Encoder** ([`WhisperEncoder`]): two convolutions over the log-mel
//!   frames (kernel 3, strides 1 and 2, GELU after each), the sinusoidal
//!   position table the checkpoint stores, pre-LN layers of bidirectional
//!   attention and a GELU MLP, a final LayerNorm. 3000 frames (30 s) give
//!   1500 hidden states.
//! - **Decoder** ([`WhisperDecoder`]): token and learned position
//!   embeddings, pre-LN layers of causal self-attention over a KV cache,
//!   cross-attention over the encoder states (their keys and values
//!   computed once per window) and a GELU MLP, a final LayerNorm, and the
//!   token embeddings as the output projection.
//!
//! Every projection has a bias except the keys' (zeros are stacked in).

use webslm_core::{WeightFormat, WeightSource};
use webslm_ops::{AttentionParams, Backend, EncoderAttentionParams, Gelu};

use crate::blocks::{Conv1d, LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// LayerNorm epsilon of every Whisper norm (`nn.LayerNorm`'s default).
const EPS: f64 = 1e-5;

/// Attention projections of a layer, with query, key and value stacked.
struct SelfAttention<B: Backend> {
    norm: LayerNorm<B>,
    qkv: Linear<B>,
    out: Linear<B>,
}

impl<B: Backend> SelfAttention<B> {
    async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        norm: &str,
    ) -> Result<Self> {
        let names = ["q_proj", "k_proj", "v_proj"].map(|n| format!("{prefix}.{n}"));
        Ok(Self {
            norm: LayerNorm::load(loader, norm, EPS).await?,
            qkv: Linear::load_stacked(loader, &names).await?.0,
            out: Linear::load(loader, &format!("{prefix}.out_proj")).await?,
        })
    }
}

/// The GELU MLP of a layer with its norm.
struct Mlp<B: Backend> {
    norm: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, layer: &str) -> Result<Self> {
        Ok(Self {
            norm: LayerNorm::load(loader, &format!("{layer}.final_layer_norm"), EPS).await?,
            fc1: Linear::load(loader, &format!("{layer}.fc1")).await?,
            fc2: Linear::load(loader, &format!("{layer}.fc2")).await?,
        })
    }

    /// `x + fc2(gelu(fc1(norm(x))))`.
    fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        let h = self.norm.forward(b, x)?;
        let h = self.fc1.forward(b, &h)?;
        let h = b.gelu(&h, Gelu::Erf).map_err(backend)?;
        self.fc2.forward_residual(b, &h, x, None)
    }
}

struct EncoderLayer<B: Backend> {
    attention: SelfAttention<B>,
    mlp: Mlp<B>,
}

/// Whisper's audio encoder: log-mel frames to hidden states.
///
/// A public block: a custom head (voice activity, end of turn, audio
/// classification) loads it from any Whisper-style checkpoint with
/// [`WhisperEncoder::load`] and reads its states from
/// [`WhisperEncoder::forward`].
pub struct WhisperEncoder<B: Backend> {
    conv1: Conv1d<B>,
    conv2: Conv1d<B>,
    /// `[max_positions, hidden]`.
    positions: B::Tensor,
    layers: Vec<EncoderLayer<B>>,
    norm: LayerNorm<B>,
    heads: usize,
    hidden: usize,
    max_positions: usize,
}

impl<B: Backend> WhisperEncoder<B> {
    /// Loads the encoder under `prefix` (`model.encoder` in Hugging Face
    /// checkpoints) with `heads` attention heads. Layers are read until
    /// one is missing.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        heads: usize,
    ) -> Result<Self> {
        let conv1 = Conv1d::load(loader, &format!("{prefix}.conv1"), 1, 1).await?;
        let conv2 = Conv1d::load(loader, &format!("{prefix}.conv2"), 2, 1).await?;
        let hidden = conv2.out_channels();
        let positions_name = format!("{prefix}.embed_positions.weight");
        let shape = loader.shape(&positions_name)?;
        let [max_positions, width] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{positions_name}` has shape {shape:?}"
            )));
        };
        if width != hidden || conv1.out_channels() != conv2.in_channels() {
            return Err(ModelError::Weights(format!(
                "encoder widths: conv1 {} -> {}, conv2 {} -> {hidden}, positions {width}",
                conv1.in_channels(),
                conv1.out_channels(),
                conv2.in_channels()
            )));
        }
        let positions = loader.tensor(&positions_name, max_positions, width).await?;
        let mut layers = Vec::new();
        loop {
            let l = format!("{prefix}.layers.{}", layers.len());
            if !loader.has(&format!("{l}.self_attn.q_proj.weight")) {
                break;
            }
            layers.push(EncoderLayer {
                attention: SelfAttention::load(
                    loader,
                    &format!("{l}.self_attn"),
                    &format!("{l}.self_attn_layer_norm"),
                )
                .await?,
                mlp: Mlp::load(loader, &l).await?,
            });
        }
        check_heads(heads, hidden, layers.first().map(|l| &l.attention))?;
        Ok(Self {
            conv1,
            conv2,
            positions,
            layers,
            norm: LayerNorm::load(loader, &format!("{prefix}.layer_norm"), EPS).await?,
            heads,
            hidden,
            max_positions,
        })
    }

    /// Width of the hidden states (`d_model`).
    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// Mel bins of the input frames.
    pub fn n_mels(&self) -> usize {
        self.conv1.in_channels()
    }

    /// Largest number of output states (1500: 3000 input frames).
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// Number of output states of `frames` mel frames.
    pub(crate) fn output_len(&self, frames: usize) -> usize {
        self.conv2.output_len(self.conv1.output_len(frames))
    }

    /// Number of layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Every linear layer.
    pub fn linears(&self) -> Vec<&Linear<B>> {
        self.layers
            .iter()
            .flat_map(|l| [&l.attention.qkv, &l.attention.out, &l.mlp.fc1, &l.mlp.fc2])
            .collect()
    }

    /// The last hidden states (`[frames / 2, hidden]`) of time-major mel
    /// frames (`[frames, n_mels]`, see
    /// [`MelFeatures::time_major`](webslm_core::MelFeatures::time_major)).
    pub fn forward(&self, b: &B, frames: &B::Tensor) -> Result<B::Tensor> {
        let x = self.conv1.forward(b, frames)?;
        let x = b.gelu(&x, Gelu::Erf).map_err(backend)?;
        let x = self.conv2.forward(b, &x)?;
        let x = b.gelu(&x, Gelu::Erf).map_err(backend)?;
        let [len, _] = b.shape(&x);
        if len > self.max_positions {
            return Err(ModelError::State(format!(
                "{len} encoder positions, above the model's {}",
                self.max_positions
            )));
        }
        let positions = if len == self.max_positions {
            self.positions.clone()
        } else {
            b.slice_rows(&self.positions, 0, len).map_err(backend)?
        };
        let mut x = b.add(&x, &positions).map_err(backend)?;
        let params = encoder_params(self.heads, self.hidden);
        for layer in &self.layers {
            let a = &layer.attention;
            let h = a.norm.forward(b, &x)?;
            let qkv = a.qkv.forward(b, &h)?;
            let parts = b.split_cols(&qkv, &[self.hidden; 3]).map_err(backend)?;
            let attn = b
                .encoder_attention(&parts[0], &parts[1], &parts[2], &params)
                .map_err(backend)?;
            x = a.out.forward_residual(b, &attn, &x, None)?;
            x = layer.mlp.forward(b, &x)?;
        }
        self.norm.forward(b, &x)
    }
}

fn encoder_params(heads: usize, hidden: usize) -> EncoderAttentionParams {
    let head_dim = hidden / heads;
    EncoderAttentionParams {
        num_heads: heads,
        head_dim,
        scale: 1.0 / (head_dim as f32).sqrt(),
        window: None,
    }
}

fn check_heads<B: Backend>(
    heads: usize,
    hidden: usize,
    attention: Option<&SelfAttention<B>>,
) -> Result<()> {
    let Some(attention) = attention else {
        return Err(ModelError::Weights("no Whisper layer found".to_owned()));
    };
    if heads == 0
        || hidden == 0
        || !hidden.is_multiple_of(heads)
        || attention.qkv.out_features() != 3 * hidden
    {
        return Err(ModelError::Weights(format!(
            "{heads} heads for a width of {hidden}"
        )));
    }
    Ok(())
}

struct DecoderLayer<B: Backend> {
    attention: SelfAttention<B>,
    cross_norm: LayerNorm<B>,
    cross_q: Linear<B>,
    /// Keys and values of the encoder states, stacked.
    cross_kv: Linear<B>,
    cross_out: Linear<B>,
    mlp: Mlp<B>,
}

/// Whisper's text decoder.
pub struct WhisperDecoder<B: Backend> {
    /// Token embeddings, also the output projection.
    tokens: B::Weight,
    /// A separate output projection (`proj_out`), when the checkpoint has
    /// one that is not the token embeddings.
    output: Option<B::Weight>,
    /// Learned positions, `[max_positions, hidden]`.
    positions: B::Weight,
    layers: Vec<DecoderLayer<B>>,
    norm: LayerNorm<B>,
    heads: usize,
    hidden: usize,
    vocab: usize,
    max_positions: usize,
}

/// The decoder's state for one window: self-attention caches, the
/// encoder's keys and values, and the number of positions held.
pub struct DecoderState<B: Backend> {
    caches: Vec<B::KvCache>,
    cross: Vec<(B::Tensor, B::Tensor)>,
    len: usize,
}

impl<B: Backend> DecoderState<B> {
    /// Positions held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no position is held.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: Backend> WhisperDecoder<B> {
    /// Loads the decoder under `prefix` (`model.decoder`) with `heads`
    /// attention heads; the embeddings (and a separate `output` projection
    /// when given) in `embedding_format`.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        heads: usize,
        output: Option<&str>,
        embedding_format: WeightFormat,
    ) -> Result<Self> {
        let tokens_name = format!("{prefix}.embed_tokens.weight");
        let shape = loader.shape(&tokens_name)?;
        let [vocab, hidden] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{tokens_name}` has shape {shape:?}"
            )));
        };
        let embeddings = loader.with_format(embedding_format);
        let tokens = embeddings.weight(&tokens_name).await?;
        let output = match output {
            Some(name) => Some(embeddings.weight(name).await?),
            None => None,
        };
        let positions_name = format!("{prefix}.embed_positions.weight");
        let positions = loader
            .with_format(WeightFormat::F32)
            .weight(&positions_name)
            .await?;
        let [max_positions, width] = loader.backend.weight_shape(&positions);
        if width != hidden {
            return Err(ModelError::Weights(format!(
                "`{positions_name}` is {width} wide, the embeddings {hidden}"
            )));
        }
        let mut layers = Vec::new();
        loop {
            let l = format!("{prefix}.layers.{}", layers.len());
            if !loader.has(&format!("{l}.self_attn.q_proj.weight")) {
                break;
            }
            let cross = format!("{l}.encoder_attn");
            let kv = [format!("{cross}.k_proj"), format!("{cross}.v_proj")];
            layers.push(DecoderLayer {
                attention: SelfAttention::load(
                    loader,
                    &format!("{l}.self_attn"),
                    &format!("{l}.self_attn_layer_norm"),
                )
                .await?,
                cross_norm: LayerNorm::load(loader, &format!("{l}.encoder_attn_layer_norm"), EPS)
                    .await?,
                cross_q: Linear::load(loader, &format!("{cross}.q_proj")).await?,
                cross_kv: Linear::load_stacked(loader, &kv).await?.0,
                cross_out: Linear::load(loader, &format!("{cross}.out_proj")).await?,
                mlp: Mlp::load(loader, &l).await?,
            });
        }
        check_heads(heads, hidden, layers.first().map(|l| &l.attention))?;
        Ok(Self {
            tokens,
            output,
            positions,
            layers,
            norm: LayerNorm::load(loader, &format!("{prefix}.layer_norm"), EPS).await?,
            heads,
            hidden,
            vocab,
            max_positions,
        })
    }

    /// Size of the vocabulary (logits per position).
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// Largest number of positions (448).
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// Number of layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Every linear layer.
    pub fn linears(&self) -> Vec<&Linear<B>> {
        self.layers
            .iter()
            .flat_map(|l| {
                [
                    &l.attention.qkv,
                    &l.attention.out,
                    &l.cross_q,
                    &l.cross_kv,
                    &l.cross_out,
                    &l.mlp.fc1,
                    &l.mlp.fc2,
                ]
            })
            .collect()
    }

    /// A state for a new window over `encoder_states` (`[n, hidden]`):
    /// empty caches, and the cross-attention keys and values.
    pub fn new_state(&self, b: &B, encoder_states: &B::Tensor) -> Result<DecoderState<B>> {
        let head_dim = self.hidden / self.heads;
        let mut caches = Vec::with_capacity(self.layers.len());
        let mut cross = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            caches.push(
                b.kv_cache(self.heads, head_dim, self.max_positions)
                    .map_err(backend)?,
            );
            let kv = layer.cross_kv.forward(b, encoder_states)?;
            let parts = b.split_cols(&kv, &[self.hidden; 2]).map_err(backend)?;
            let mut parts = parts.into_iter();
            match (parts.next(), parts.next()) {
                (Some(k), Some(v)) => cross.push((k, v)),
                _ => return Err(ModelError::State("cross-attention split".to_owned())),
            }
        }
        Ok(DecoderState {
            caches,
            cross,
            len: 0,
        })
    }

    /// Runs `ids` at the next positions of `state` and returns the logits
    /// of the last one (`[1, vocab]`).
    pub fn forward(&self, b: &B, ids: &[u32], state: &mut DecoderState<B>) -> Result<B::Tensor> {
        let start = state.len;
        if ids.is_empty() || start + ids.len() > self.max_positions {
            return Err(ModelError::State(format!(
                "{} tokens after {start}: the decoder holds {} positions",
                ids.len(),
                self.max_positions
            )));
        }
        let positions: Vec<u32> = (start..start + ids.len()).map(|p| p as u32).collect();
        let x = b.embedding(&self.tokens, ids).map_err(backend)?;
        let pos = b.embedding(&self.positions, &positions).map_err(backend)?;
        let mut x = b.add(&x, &pos).map_err(backend)?;
        let head_dim = self.hidden / self.heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let self_params = AttentionParams {
            num_heads: self.heads,
            num_kv_heads: self.heads,
            head_dim,
            scale,
            start_pos: start,
            sliding_window: None,
        };
        let cross_params = encoder_params(self.heads, self.hidden);
        for ((layer, cache), (k_enc, v_enc)) in
            self.layers.iter().zip(&mut state.caches).zip(&state.cross)
        {
            let a = &layer.attention;
            let h = a.norm.forward(b, &x)?;
            let qkv = a.qkv.forward(b, &h)?;
            let parts = b.split_cols(&qkv, &[self.hidden; 3]).map_err(backend)?;
            b.kv_append(cache, &parts[1], &parts[2]).map_err(backend)?;
            let attn = b
                .attention(&parts[0], cache, &self_params)
                .map_err(backend)?;
            x = a.out.forward_residual(b, &attn, &x, None)?;

            let h = layer.cross_norm.forward(b, &x)?;
            let q = layer.cross_q.forward(b, &h)?;
            let attn = b
                .encoder_attention(&q, k_enc, v_enc, &cross_params)
                .map_err(backend)?;
            x = layer.cross_out.forward_residual(b, &attn, &x, None)?;
            x = layer.mlp.forward(b, &x)?;
        }
        state.len += ids.len();
        let last = if ids.len() == 1 {
            x
        } else {
            b.slice_rows(&x, ids.len() - 1, 1).map_err(backend)?
        };
        let last = self.norm.forward(b, &last)?;
        b.matmul(&last, self.output.as_ref().unwrap_or(&self.tokens))
            .map_err(backend)
    }
}
