//! Speech recognition: Whisper-style encoder-decoder models.
//!
//! [`SpeechModel`] loads a Whisper checkpoint (`model_type: "whisper"`:
//! `openai/whisper-tiny`, `-base`, `-small`, the English-only `.en`
//! variants, distil-whisper and the large-v3 family with 128 mel bins) on
//! any [`Backend`] and transcribes 16 kHz mono audio:
//!
//! 1. the audio is cut into 30 s windows, each turned into log-mel features
//!    exactly as `transformers`' `WhisperFeatureExtractor` does
//!    ([`webslm_core::MelExtractor`]);
//! 2. the encoder turns each window into 1500 hidden states;
//! 3. the decoder generates greedily from the prompt
//!    `<|startoftranscript|><|lang|><|task|><|notimestamps|>` (English-only
//!    checkpoints: `<|startoftranscript|><|notimestamps|>`), with the
//!    checkpoint's `suppress_tokens` masked at every step and its
//!    `begin_suppress_tokens` at the first, until `<|endoftext|>` or the
//!    decoder's 448 positions: `transformers`' greedy `generate` without
//!    timestamps. Without a language, a multilingual checkpoint detects it
//!    on the first window (the most likely language token after
//!    `<|startoftranscript|>`).
//!
//! The windows are transcribed one after the other, independently, and
//! their texts joined: a word cut by a window boundary may be misheard.
//!
//! The encoder alone is a public block ([`WhisperEncoder`]): custom heads
//! (voice activity, end-of-turn, classification) read its states with
//! [`SpeechModel::encoder_states`] or load it into their own architecture.

pub mod languages;
mod whisper;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::size::clamped;
use webslm_core::{
    Audio, FileRecord, IncrementalDecoder, MelConfig, MelExtractor, MelFeatures, ModelConfig,
    RecordingSource, Tokenizer, WeightFormat, WeightSource,
};
use webslm_ops::Backend;

pub use languages::{LANGUAGES, language_code, language_name};
pub use whisper::{DecoderState, WhisperDecoder, WhisperEncoder};

use crate::blocks::{Linear, Loader};
use crate::encoder::config_usize;
use crate::error::{ModelError, Result, backend};
use crate::text::LoadOptions;

/// The `model_type` values [`SpeechModel`] loads.
pub fn supported_speech_types() -> &'static [&'static str] {
    &["whisper"]
}

/// Whether `model_type` is a speech model this build runs.
pub fn is_speech_type(model_type: &str) -> bool {
    supported_speech_types().contains(&model_type)
}

/// What the decoder does with the speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Task {
    /// Writes the speech down in its own language.
    #[default]
    Transcribe,
    /// Translates the speech into English.
    Translate,
}

impl Task {
    /// `"transcribe"` or `"translate"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Translate => "translate",
        }
    }
}

impl std::str::FromStr for Task {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "transcribe" => Ok(Self::Transcribe),
            "translate" => Ok(Self::Translate),
            other => Err(format!(
                "unknown task `{other}`: expected `transcribe` or `translate`"
            )),
        }
    }
}

/// Settings of [`SpeechModel::transcribe`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TranscribeOptions {
    /// The spoken language, as a code (`"en"`), a name (`"english"`) or a
    /// token (`"<|en|>"`). `None`: detected on the first window
    /// (multilingual checkpoints; English-only ones need none).
    pub language: Option<String>,
    /// Transcribe (the default) or translate into English.
    pub task: Task,
    /// Largest number of tokens generated per 30 s window (`None`: until the
    /// decoder's positions run out).
    pub max_new_tokens: Option<usize>,
}

/// The transcription of one 30 s window.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// Start, in seconds from the beginning of the audio.
    pub start: f64,
    /// End, in seconds.
    pub end: f64,
    /// The text, special tokens removed.
    pub text: String,
    /// The generated token ids (the prompt and `<|endoftext|>` excluded).
    pub tokens: Vec<u32>,
}

/// The result of [`SpeechModel::transcribe`].
#[derive(Debug, Clone, PartialEq)]
pub struct Transcription {
    /// The whole text, its windows joined, surrounding spaces trimmed.
    pub text: String,
    /// The language code used (given or detected); `None` for
    /// English-only checkpoints.
    pub language: Option<String>,
    /// Length of the audio in seconds.
    pub duration: f64,
    /// One segment per window.
    pub segments: Vec<Segment>,
    /// Whether the callback stopped the transcription early.
    pub stopped: bool,
}

impl Transcription {
    /// Tokens generated over every window.
    pub fn num_tokens(&self) -> usize {
        self.segments.iter().map(|s| s.tokens.len()).sum()
    }
}

/// The special tokens and decoding rules of a checkpoint
/// (`generation_config.json`, with `config.json` and the tokenizer as
/// fallbacks).
#[derive(Debug, Clone)]
struct DecodingRules {
    start: u32,
    end: u32,
    no_timestamps: u32,
    transcribe: Option<u32>,
    translate: Option<u32>,
    /// `(code, token id)` of each language token.
    languages: Vec<(String, u32)>,
    suppress: Vec<u32>,
    begin_suppress: Vec<u32>,
    max_length: usize,
    multilingual: bool,
}

fn ids(value: Option<&serde_json::Value>) -> Vec<u32> {
    value
        .and_then(serde_json::Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(serde_json::Value::as_u64)
                .filter_map(|v| u32::try_from(v).ok())
                .collect()
        })
        .unwrap_or_default()
}

impl DecodingRules {
    fn read(
        config: &ModelConfig,
        generation: Option<&serde_json::Value>,
        tokenizer: &Tokenizer,
    ) -> Result<Self> {
        let field = |key: &str| {
            generation
                .and_then(|g| g.get(key))
                .filter(|v| !v.is_null())
                .or_else(|| config.get(key))
        };
        let id = |key: &str, token: &str| -> Result<u32> {
            field(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .or_else(|| tokenizer.token_to_id(token))
                .ok_or_else(|| ModelError::Weights(format!("no `{key}` and no `{token}` token")))
        };
        let start = id("decoder_start_token_id", "<|startoftranscript|>")?;
        let end = id("eos_token_id", "<|endoftext|>")?;
        let no_timestamps = id("no_timestamps_token_id", "<|notimestamps|>")?;
        let task = |name: &str| {
            field("task_to_id")
                .and_then(|t| t.get(name))
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .or_else(|| tokenizer.token_to_id(&format!("<|{name}|>")))
        };
        let mut languages: Vec<(String, u32)> =
            match field("lang_to_id").and_then(serde_json::Value::as_object) {
                Some(map) => map
                    .iter()
                    .filter_map(|(token, id)| {
                        let code = token.strip_prefix("<|")?.strip_suffix("|>")?;
                        Some((code.to_owned(), u32::try_from(id.as_u64()?).ok()?))
                    })
                    .collect(),
                None => LANGUAGES
                    .iter()
                    .filter_map(|(code, _)| {
                        Some((
                            (*code).to_owned(),
                            tokenizer.token_to_id(&format!("<|{code}|>"))?,
                        ))
                    })
                    .collect(),
            };
        languages.sort_by_key(|(_, id)| *id);
        let multilingual = field("is_multilingual")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(languages.len() > 1);
        if !multilingual {
            languages.clear();
        }
        let max_length = field("max_length")
            .and_then(serde_json::Value::as_u64)
            .map_or(448, clamped);
        Ok(Self {
            start,
            end,
            no_timestamps,
            transcribe: task("transcribe"),
            translate: task("translate"),
            languages,
            suppress: ids(field("suppress_tokens")),
            begin_suppress: ids(field("begin_suppress_tokens")),
            max_length,
            multilingual,
        })
    }

    /// The first timestamp token (`<|0.00|>`): ids from it on are
    /// timestamps, removed from the text.
    fn timestamp_begin(&self) -> u32 {
        self.no_timestamps.saturating_add(1)
    }
}

/// A `[1, vocab]` mask: 0, or a large negative value at `ids` (or
/// everywhere but `ids` when `keep`).
fn mask<B: Backend>(b: &B, vocab: usize, ids: &[u32], keep: bool) -> Result<B::Tensor> {
    const OFF: f32 = -1e30;
    let (base, mark) = if keep { (OFF, 0.0) } else { (0.0, OFF) };
    let mut values = vec![base; vocab];
    for &id in ids {
        if let Some(v) = values.get_mut(id as usize) {
            *v = mark;
        }
    }
    b.tensor(&values, [1, vocab]).map_err(backend)
}

/// A loaded speech recognition model: Whisper's encoder and decoder, its
/// tokenizer and mel features.
pub struct SpeechModel<B: Backend> {
    /// The parsed `config.json`.
    pub config: ModelConfig,
    /// The files read while loading.
    pub files: Vec<FileRecord>,
    tokenizer: Tokenizer,
    mel: MelExtractor,
    encoder: WhisperEncoder<B>,
    decoder: WhisperDecoder<B>,
    rules: DecodingRules,
    /// Masks of `suppress_tokens`, of `suppress_tokens` and
    /// `begin_suppress_tokens`, and of everything but the language tokens.
    suppress: B::Tensor,
    begin_suppress: B::Tensor,
    language_mask: Option<B::Tensor>,
    backend: B,
    parameters: u64,
    weight_format: WeightFormat,
}

impl<B: Backend> SpeechModel<B> {
    /// Loads a Whisper checkpoint from `source`: `config.json`,
    /// `tokenizer.json`, the optional `generation_config.json` and
    /// `preprocessor_config.json`, and the weights, matrices converted to
    /// `options.weight_format` (the embeddings to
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
                "LoRA adapters apply to language models, not speech models".to_owned(),
            ));
        }
        let source = RecordingSource::new(source);
        let config = ModelConfig::from_slice(&source.read("config.json", None).await?)?;
        if !is_speech_type(&config.model_type) {
            return Err(
                if crate::supported_model_types().contains(&config.model_type.as_str())
                    || crate::encoder::is_encoder_type(&config.model_type)
                    || crate::family::family(&config.model_type).is_some()
                {
                    ModelError::UnsupportedTask(format!(
                        "`{}` is not a speech recognition model: it has no `transcribe`",
                        config.model_type
                    ))
                } else {
                    ModelError::UnsupportedArchitecture(config.model_type.clone())
                },
            );
        }
        let tokenizer = Tokenizer::from_bytes(&source.read("tokenizer.json", None).await?)?;
        let generation = webslm_core::source::read_optional(&source, "generation_config.json")
            .await?
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        let rules = DecodingRules::read(&config, generation.as_ref(), &tokenizer)?;
        let mel_config =
            match webslm_core::source::read_optional(&source, "preprocessor_config.json").await? {
                Some(bytes) => MelConfig::from_preprocessor_json(&bytes)?,
                None => MelConfig::whisper(config_usize(&config, "num_mel_bins").unwrap_or(80)),
            };
        let checkpoint = Checkpoint::open(&source).await?;
        let parameters = checkpoint.num_parameters();
        let loader = Loader {
            checkpoint: &checkpoint,
            backend: &backend,
            format: options.weight_format,
            transform: options.transform.as_deref(),
            cache: options.weight_cache.as_deref(),
        };
        let prefix = if loader.has("model.encoder.conv1.weight") {
            "model."
        } else {
            ""
        };
        let encoder = WhisperEncoder::load(
            &loader,
            &format!("{prefix}encoder"),
            config_usize(&config, "encoder_attention_heads")?,
        )
        .await?;
        let output = loader.has("proj_out.weight").then_some("proj_out.weight");
        let decoder = WhisperDecoder::load(
            &loader,
            &format!("{prefix}decoder"),
            config_usize(&config, "decoder_attention_heads")?,
            output,
            crate::memory::embedding_format(options),
        )
        .await?;
        let weight_format = loader.stored_format();
        drop(checkpoint);
        if encoder.n_mels() != mel_config.n_mels {
            return Err(ModelError::Weights(format!(
                "the encoder reads {} mel bins, the feature extractor makes {}",
                encoder.n_mels(),
                mel_config.n_mels
            )));
        }
        let positions = encoder.output_len(mel_config.frames());
        if positions == 0 || positions > encoder.max_positions() {
            return Err(ModelError::Weights(format!(
                "a window of {} samples makes {positions} encoder positions, the encoder has {}",
                mel_config.n_samples,
                encoder.max_positions()
            )));
        }
        let vocab = decoder.vocab_size();
        let suppress = mask(&backend, vocab, &rules.suppress, false)?;
        let begin: Vec<u32> = rules
            .suppress
            .iter()
            .chain(&rules.begin_suppress)
            .copied()
            .collect();
        let begin_suppress = mask(&backend, vocab, &begin, false)?;
        let language_mask = if rules.multilingual {
            let ids: Vec<u32> = rules.languages.iter().map(|(_, id)| *id).collect();
            Some(mask(&backend, vocab, &ids, true)?)
        } else {
            None
        };
        backend.synchronize().await.map_err(crate::error::backend)?;
        Ok(Self {
            config,
            files: source.records(),
            tokenizer,
            mel: MelExtractor::new(mel_config)?,
            encoder,
            decoder,
            rules,
            suppress,
            begin_suppress,
            language_mask,
            backend,
            parameters,
            weight_format,
        })
    }

    /// The backend the network runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// The log-mel feature extractor.
    pub fn mel(&self) -> &MelExtractor {
        &self.mel
    }

    /// Sample rate of the audio the model reads (16 kHz).
    pub fn sample_rate(&self) -> u32 {
        self.mel.config().sample_rate
    }

    /// Samples of one window (30 s).
    pub fn window_samples(&self) -> usize {
        self.mel.config().n_samples
    }

    /// The audio encoder.
    pub fn encoder(&self) -> &WhisperEncoder<B> {
        &self.encoder
    }

    /// The text decoder.
    pub fn decoder(&self) -> &WhisperDecoder<B> {
        &self.decoder
    }

    /// Width of the encoder states.
    pub fn hidden_size(&self) -> usize {
        self.encoder.hidden_size()
    }

    /// Values in the checkpoint's tensors.
    pub fn num_parameters(&self) -> u64 {
        self.parameters
    }

    /// Format the weight matrices are stored in.
    pub fn weight_format(&self) -> WeightFormat {
        self.weight_format
    }

    /// Whether the checkpoint knows several languages (and translates).
    pub fn is_multilingual(&self) -> bool {
        self.rules.multilingual
    }

    /// Codes of the languages the checkpoint has tokens for (none for
    /// English-only checkpoints).
    pub fn languages(&self) -> Vec<&str> {
        self.rules
            .languages
            .iter()
            .map(|(c, _)| c.as_str())
            .collect()
    }

    /// Every linear layer, encoder first.
    pub fn linears(&self) -> Vec<&Linear<B>> {
        let mut out = self.encoder.linears();
        out.extend(self.decoder.linears());
        out
    }

    /// Log-mel features of one window of 16 kHz samples (padded or cut to
    /// 30 s).
    pub fn features(&self, samples: &[f32]) -> MelFeatures {
        self.mel.extract(samples)
    }

    /// The encoder's last hidden states of `features`, on the backend
    /// (`[frames / 2, hidden_size]`).
    pub fn encode(&self, features: &MelFeatures) -> Result<B::Tensor> {
        let b = &self.backend;
        let frames = b
            .tensor(&features.time_major(), [features.frames, features.n_mels])
            .map_err(backend)?;
        self.encoder.forward(b, &frames)
    }

    /// The encoder's last hidden states of the first 30 s of `samples`
    /// (16 kHz mono), on the host: `1500 * hidden_size` values, one row per
    /// 20 ms.
    pub async fn encoder_states(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let states = self.encode(&self.features(samples))?;
        self.backend.read(&states).await.map_err(backend)
    }

    /// The most likely language of the speech whose encoder states are
    /// `states` (its code), `None` for English-only checkpoints.
    pub async fn detect_language(&self, states: &B::Tensor) -> Result<Option<String>> {
        let Some(language_mask) = &self.language_mask else {
            return Ok(None);
        };
        let b = &self.backend;
        let mut state = self.decoder.new_state(b, states)?;
        let logits = self.decoder.forward(b, &[self.rules.start], &mut state)?;
        let masked = b.add(&logits, language_mask).map_err(backend)?;
        let id = self.argmax(&masked).await?;
        Ok(self
            .rules
            .languages
            .iter()
            .find(|(_, l)| *l == id)
            .map(|(code, _)| code.clone()))
    }

    async fn argmax(&self, logits: &B::Tensor) -> Result<u32> {
        let top = self.backend.top_k(logits, 1).await.map_err(backend)?;
        top.first()
            .and_then(|row| row.first())
            .map(|&(id, _)| id)
            .ok_or_else(|| ModelError::State("no logit to choose from".to_owned()))
    }

    /// The decoder prompt for `language` (a code the checkpoint knows) and
    /// `task`.
    pub fn prompt(&self, language: Option<&str>, task: Task) -> Result<Vec<u32>> {
        let r = &self.rules;
        if !r.multilingual {
            if task == Task::Translate {
                return Err(ModelError::UnsupportedTask(
                    "this English-only checkpoint cannot translate".to_owned(),
                ));
            }
            if let Some(l) = language.filter(|l| language_code(l) != Some("en")) {
                return Err(ModelError::UnsupportedTask(format!(
                    "this English-only checkpoint cannot transcribe `{l}`"
                )));
            }
            return Ok(vec![r.start, r.no_timestamps]);
        }
        let mut prompt = vec![r.start];
        if let Some(language) = language {
            let code = language_code(language).unwrap_or(language);
            let id = r
                .languages
                .iter()
                .find(|(c, _)| c == code)
                .map(|(_, id)| *id)
                .ok_or_else(|| {
                    ModelError::UnsupportedTask(format!(
                        "the checkpoint does not know the language `{language}`"
                    ))
                })?;
            prompt.push(id);
        }
        let task_id = match task {
            Task::Transcribe => r.transcribe,
            Task::Translate => r.translate,
        }
        .ok_or_else(|| {
            ModelError::UnsupportedTask(format!("the checkpoint has no `{}` token", task.as_str()))
        })?;
        prompt.push(task_id);
        prompt.push(r.no_timestamps);
        Ok(prompt)
    }

    /// Generates greedily from `prompt` over encoder states `states` until
    /// `<|endoftext|>`, the decoder's positions run out, or
    /// `max_new_tokens`. `on_token` sees every token and stops the
    /// generation by returning `false` (it is awaited, so that a host can
    /// yield to its event loop between tokens). Returns the tokens and
    /// whether `on_token` stopped it.
    pub async fn generate(
        &self,
        states: &B::Tensor,
        prompt: &[u32],
        max_new_tokens: Option<usize>,
        mut on_token: impl AsyncFnMut(u32) -> Result<bool>,
    ) -> Result<(Vec<u32>, bool)> {
        let b = &self.backend;
        let limit = self
            .rules
            .max_length
            .min(self.decoder.max_positions())
            .saturating_sub(prompt.len());
        let limit = max_new_tokens.map_or(limit, |m| m.min(limit));
        let mut state = self.decoder.new_state(b, states)?;
        let mut tokens = Vec::new();
        if limit == 0 {
            return Ok((tokens, false));
        }
        let mut logits = self.decoder.forward(b, prompt, &mut state)?;
        loop {
            let mask = if tokens.is_empty() {
                &self.begin_suppress
            } else {
                &self.suppress
            };
            let masked = b.add(&logits, mask).map_err(backend)?;
            let id = self.argmax(&masked).await?;
            if id == self.rules.end {
                return Ok((tokens, false));
            }
            tokens.push(id);
            if !on_token(id).await? {
                return Ok((tokens, true));
            }
            if tokens.len() >= limit {
                return Ok((tokens, false));
            }
            logits = self.decoder.forward(b, &[id], &mut state)?;
        }
    }

    /// The text of generated tokens (special and timestamp tokens removed).
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let text: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&t| t < self.rules.timestamp_begin())
            .collect();
        Ok(self.tokenizer.decode(&text, true)?)
    }

    /// Transcribes (or translates) `audio`, resampled to 16 kHz when it is
    /// not, 30 s at a time (see the [module docs](self)). `on_text` receives
    /// the text as it is generated and stops the transcription by returning
    /// `false`. It is also called with an empty text before each window but
    /// the first, so that a long silence can be stopped too.
    pub async fn transcribe(
        &self,
        audio: &Audio,
        options: &TranscribeOptions,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<Transcription> {
        self.transcribe_with(audio, options, async |text: &str| on_text(text))
            .await
    }

    /// [`transcribe`](Self::transcribe) with an asynchronous callback,
    /// awaited after every piece of text (a host yields to its event loop
    /// there, to see a cancellation).
    pub async fn transcribe_with(
        &self,
        audio: &Audio,
        options: &TranscribeOptions,
        mut on_text: impl AsyncFnMut(&str) -> bool,
    ) -> Result<Transcription> {
        let rate = self.sample_rate();
        let resampled;
        let samples = if audio.sample_rate == rate {
            &audio.samples
        } else {
            resampled = audio.resampled(rate)?.samples;
            &resampled
        };
        let duration = audio.duration();
        let window = self.window_samples();
        let mut language = match &options.language {
            Some(l) if self.rules.multilingual => Some(
                language_code(l)
                    .map(str::to_owned)
                    .unwrap_or_else(|| l.clone()),
            ),
            _ => None,
        };
        // Checks the language and task before running anything.
        self.prompt(
            language.as_deref().or(options.language.as_deref()),
            options.task,
        )?;
        if samples.is_empty() {
            return Ok(Transcription {
                text: String::new(),
                language,
                duration,
                segments: Vec::new(),
                stopped: false,
            });
        }
        let mut decoder = IncrementalDecoder::new(true);
        let mut segments = Vec::new();
        let mut stopped = false;
        let count = samples.len().div_ceil(window);
        for i in 0..count {
            // Silent windows generate no text: ask here too.
            if i > 0 && !on_text("").await {
                stopped = true;
                break;
            }
            let chunk = samples
                .get(i * window..samples.len().min((i + 1) * window))
                .unwrap_or_default();
            let states = self.encode(&self.features(chunk))?;
            if language.is_none() && self.rules.multilingual {
                language = self.detect_language(&states).await?;
            }
            let prompt = self.prompt(language.as_deref(), options.task)?;
            let timestamp_begin = self.rules.timestamp_begin();
            let (tokens, halted) = self
                .generate(&states, &prompt, options.max_new_tokens, async |id| {
                    if id >= timestamp_begin {
                        return Ok(true);
                    }
                    let delta = decoder.push(&self.tokenizer, id)?;
                    Ok(delta.is_empty() || on_text(&delta).await)
                })
                .await?;
            let start = (i * window) as f64 / f64::from(rate);
            segments.push(Segment {
                start,
                end: (start + window as f64 / f64::from(rate)).min(duration.max(start)),
                text: self.decode(&tokens)?,
                tokens,
            });
            if halted {
                stopped = true;
                break;
            }
        }
        let rest = decoder.flush(&self.tokenizer)?;
        if !rest.is_empty() && !stopped {
            on_text(&rest).await;
        }
        let text: String = segments.iter().map(|s| s.text.as_str()).collect();
        Ok(Transcription {
            text: text.trim().to_owned(),
            language,
            duration,
            segments,
            stopped,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_cpu::CpuBackend;

    #[test]
    fn conv1d_matches_a_direct_convolution() {
        let b = CpuBackend;
        for (input, out, kernel, stride, padding, len) in [
            (3, 4, 3, 1, 1, 7),
            (3, 4, 3, 2, 1, 7),
            (2, 3, 3, 2, 1, 8),
            (2, 2, 5, 2, 2, 9),
            (1, 2, 4, 3, 0, 10),
        ] {
            let weight: Vec<f32> = (0..out * input * kernel)
                .map(|i| ((i * 37 + 11) % 17) as f32 / 8.0 - 1.0)
                .collect();
            let x: Vec<f32> = (0..len * input)
                .map(|i| ((i * 13 + 5) % 11) as f32 / 5.0 - 1.0)
                .collect();
            let bias: Vec<f32> = (0..out).map(|o| o as f32 * 0.25).collect();
            let conv = crate::blocks::Conv1d::from_values(
                &b,
                &weight,
                [out, input, kernel],
                Some(b.tensor(&bias, [1, out]).unwrap()),
                stride,
                padding,
            )
            .unwrap();
            let xt = b.tensor(&x, [len, input]).unwrap();
            let y = pollster::block_on(b.read(&conv.forward(&b, &xt).unwrap())).unwrap();
            let out_len = (len + 2 * padding - kernel) / stride + 1;
            assert_eq!(y.len(), out_len * out, "{input} {out} {kernel} {stride}");
            for t in 0..out_len {
                for o in 0..out {
                    let mut acc = bias[o];
                    for j in 0..kernel {
                        let pos = (stride * t + j) as isize - padding as isize;
                        if pos < 0 || pos >= len as isize {
                            continue;
                        }
                        for c in 0..input {
                            acc +=
                                weight[(o * input + c) * kernel + j] * x[pos as usize * input + c];
                        }
                    }
                    let got = y[t * out + o];
                    assert!((got - acc).abs() < 1e-5, "{t} {o}: {got} vs {acc}");
                }
            }
        }
    }

    #[test]
    fn tasks_parse() {
        assert_eq!("translate".parse::<Task>(), Ok(Task::Translate));
        assert!("summarize".parse::<Task>().is_err());
        assert!(is_speech_type("whisper") && !is_speech_type("bert"));
    }
}
