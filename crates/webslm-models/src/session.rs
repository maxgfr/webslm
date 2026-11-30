//! Text generation: a loaded checkpoint ([`LanguageModel`]) and
//! conversations over it ([`Session`]).
//!
//! A [`Session`] owns one [`State`]. Each call renders the whole conversation
//! with the chat template, tokenizes it and reuses the longest prefix already
//! in the state, so a multi-turn chat only prefills the new turn. Models with
//! recurrent layers (LFM2 convolutions) cannot rewind; when the new prompt
//! diverges inside the cached tokens their state is rebuilt from scratch.
//!
//! Generation is pull-based: [`Generation::next`] yields one token and the
//! text it completes. Timing is left to the caller (`std::time::Instant`
//! does not exist on `wasm32-unknown-unknown`).
//!
//! For callers that pick tokens themselves (scoring, constrained or
//! speculative decoding, external memories), [`Session::score`] and
//! [`Session::step`] run teacher-forced passes and return per-position
//! logits and hidden states, and [`Session::truncate`] /
//! [`Session::reset`] manage the cache.

use std::rc::Rc;

use serde_json::{Map, Value};
use webslm_core::checkpoint::Checkpoint;
use webslm_core::source::read_optional;
use webslm_core::{
    ChatMessage, ChatTemplate, FileRecord, GenerationConfig, IncrementalDecoder, ModelConfig,
    RecordingSource, RenderOptions, Sampler, SamplingParams, Tokenizer, WeightSource,
};
use webslm_ops::Backend;

use crate::error::{ModelError, Result, backend};
use crate::text::{ForwardOptions, ForwardOutput, LoadOptions, State, TextModel};

/// A checkpoint ready to generate: weights, tokenizer, chat template and stop
/// tokens.
pub struct LanguageModel<B: Backend> {
    /// The network.
    pub model: TextModel<B>,
    /// The tokenizer from `tokenizer.json`.
    pub tokenizer: Tokenizer,
    /// The chat template, if the checkpoint has one.
    pub chat_template: Option<ChatTemplate>,
    /// Ids that end generation.
    pub stop_tokens: Vec<u32>,
    /// Defaults from `generation_config.json`.
    pub generation_config: GenerationConfig,
    /// The parsed `config.json`.
    pub config: ModelConfig,
    /// Every file read while loading, with the SHA-256 of those read whole
    /// (configs, tokenizer, template). Safetensors files are read by ranges;
    /// their hash is not computed yet.
    pub files: Vec<FileRecord>,
}

fn json_file(bytes: &[u8], file: &str) -> Result<Value> {
    serde_json::from_slice(bytes).map_err(|e| {
        ModelError::Core(webslm_core::Error::InvalidFile {
            file: file.to_owned(),
            reason: e.to_string(),
        })
    })
}

impl<B: Backend> LanguageModel<B> {
    /// Loads everything from a checkpoint laid out like a Hugging Face
    /// repository: `config.json`, `tokenizer.json`, the optional
    /// `generation_config.json`, `tokenizer_config.json`,
    /// `chat_template.jinja` and `chat_template.json`, and the safetensors
    /// weights. Any [`WeightSource`] works: a local directory, files held in
    /// memory ([`webslm_core::FilesSource`]) or a custom fetch.
    pub async fn load<S: WeightSource>(
        source: S,
        backend: B,
        options: &LoadOptions,
    ) -> Result<Self> {
        let source = RecordingSource::new(source);
        let config = ModelConfig::from_slice(&source.read("config.json", None).await?)?;
        let tokenizer = Tokenizer::from_bytes(&source.read("tokenizer.json", None).await?)?;
        let generation_config = match read_optional(&source, "generation_config.json").await? {
            Some(bytes) => GenerationConfig::from_slice(&bytes)?,
            None => GenerationConfig::default(),
        };
        let tokenizer_config = read_optional(&source, "tokenizer_config.json")
            .await?
            .map(|b| json_file(&b, "tokenizer_config.json"))
            .transpose()?;
        let template_jinja = read_optional(&source, "chat_template.jinja")
            .await?
            .map(|b| String::from_utf8_lossy(&b).into_owned());
        let template_json = read_optional(&source, "chat_template.json")
            .await?
            .map(|b| json_file(&b, "chat_template.json"))
            .transpose()?;
        let chat_template = ChatTemplate::from_checkpoint_files(
            template_jinja.as_deref(),
            tokenizer_config.as_ref(),
            template_json.as_ref(),
        )?;

        // Stop tokens: every eos id the checkpoint declares anywhere.
        let mut stop_tokens = generation_config.eos_token_ids.clone();
        stop_tokens.extend(config.text()?.eos_token_ids);
        if let Some(eos) = chat_template
            .as_ref()
            .and_then(|t| t.special_tokens().eos_token.clone())
            .or_else(|| {
                tokenizer_config
                    .as_ref()
                    .and_then(|c| webslm_core::SpecialTokens::from_tokenizer_config(c).eos_token)
            })
            && let Some(id) = tokenizer.token_to_id(&eos)
        {
            stop_tokens.push(id);
        }
        stop_tokens.sort_unstable();
        stop_tokens.dedup();

        let checkpoint = Checkpoint::open(&source).await?;
        let model = TextModel::load(&config, &checkpoint, backend, options).await?;
        drop(checkpoint);
        Ok(Self {
            model,
            tokenizer,
            chat_template,
            stop_tokens,
            generation_config,
            config,
            files: source.records(),
        })
    }

    /// Renders a conversation with the chat template, ending with the
    /// header of a new assistant turn.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        kwargs: &Map<String, Value>,
    ) -> Result<String> {
        let template = self
            .chat_template
            .as_ref()
            .ok_or(ModelError::NoChatTemplate)?;
        let options = RenderOptions {
            add_generation_prompt: true,
            kwargs: kwargs.clone(),
            now_unix_secs: None,
        };
        Ok(template.render(messages, &options)?)
    }

    /// Whether `id` ends generation.
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_tokens.binary_search(&id).is_ok()
    }
}

/// Options of a generation.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Largest number of tokens to generate.
    pub max_new_tokens: usize,
    /// How tokens are picked.
    pub sampling: SamplingParams,
    /// Strings that end generation; they are not included in the output.
    pub stop: Vec<String>,
    /// Extra chat template variables (e.g. `enable_thinking`).
    pub template_kwargs: Map<String, Value>,
    /// Keep going past stop tokens (used to compare with reference
    /// implementations).
    pub ignore_stop_tokens: bool,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            sampling: SamplingParams::greedy(),
            stop: Vec::new(),
            template_kwargs: Map::new(),
            ignore_stop_tokens: false,
        }
    }
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token was sampled.
    StopToken,
    /// One of [`GenerateOptions::stop`] appeared in the text.
    StopString,
    /// [`GenerateOptions::max_new_tokens`] was reached.
    MaxTokens,
    /// The state is full.
    ContextFull,
}

/// One generated token.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// The sampled id.
    pub token: u32,
    /// Text completed by this token (may be empty while a multi-byte
    /// character is incomplete, or held back while it may start a stop
    /// string).
    pub text: String,
    /// Set on the last step.
    pub finish: Option<FinishReason>,
}

/// Token counts of a generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenerationStats {
    /// Tokens in the rendered prompt.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the session's cache.
    pub reused_tokens: usize,
    /// Tokens generated.
    pub generated_tokens: usize,
}

/// A conversation with a model.
pub struct Session<B: Backend> {
    model: Rc<LanguageModel<B>>,
    state: State<B>,
}

impl<B: Backend> Session<B> {
    /// A session with an empty state.
    pub fn new(model: Rc<LanguageModel<B>>) -> Result<Self> {
        let state = model.model.new_state()?;
        Ok(Self { model, state })
    }

    /// The model.
    pub fn model(&self) -> &Rc<LanguageModel<B>> {
        &self.model
    }

    /// The tokens currently cached.
    pub fn state(&self) -> &State<B> {
        &self.state
    }

    /// Number of positions in the cache.
    pub fn len(&self) -> usize {
        self.state.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }

    /// Forgets the cached tokens.
    pub fn reset(&mut self) {
        self.model.model.reset_state(&mut self.state);
    }

    /// Keeps only the first `len` cached positions. Models with recurrent
    /// layers (LFM2 convolutions) can only be truncated to their current
    /// length or reset; other lengths are an error for them.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if self.model.model.truncate_state(&mut self.state, len) {
            Ok(())
        } else {
            Err(ModelError::State(format!(
                "this model has recurrent layers and cannot rewind from {} to {len} positions; reset instead",
                self.state.len()
            )))
        }
    }

    /// Teacher-forced pass: appends `ids` to the cache and returns what
    /// `options` asks for (logits of every position or the last one, hidden
    /// states after chosen layers).
    pub async fn score(&mut self, ids: &[u32], options: &ForwardOptions) -> Result<ForwardOutput> {
        let start = self.state.len();
        self.model
            .model
            .forward_with(&mut self.state, ids, start, options)
            .await
    }

    /// One decode step with a token chosen by the caller: `score` of a
    /// single id.
    pub async fn step(&mut self, id: u32, options: &ForwardOptions) -> Result<ForwardOutput> {
        self.score(&[id], options).await
    }

    /// Starts answering a conversation (the last message is usually from the
    /// user). Earlier turns already in the cache are not recomputed.
    pub fn chat(
        &mut self,
        messages: &[ChatMessage],
        options: GenerateOptions,
    ) -> Result<Generation<'_, B>> {
        let prompt = self.model.render_chat(messages, &options.template_kwargs)?;
        let ids = self.model.tokenizer.encode(&prompt, false)?;
        self.tokens(ids, options)
    }

    /// Starts a plain completion of `text`.
    pub fn complete(
        &mut self,
        text: &str,
        add_special_tokens: bool,
        options: GenerateOptions,
    ) -> Result<Generation<'_, B>> {
        let ids = self.model.tokenizer.encode(text, add_special_tokens)?;
        self.tokens(ids, options)
    }

    /// Starts generating after the prompt `ids`.
    pub fn tokens(&mut self, ids: Vec<u32>, options: GenerateOptions) -> Result<Generation<'_, B>> {
        if ids.is_empty() {
            return Err(ModelError::State("empty prompt".to_owned()));
        }
        let sampler = Sampler::new(options.sampling.clone());
        let stats = GenerationStats {
            prompt_tokens: ids.len(),
            ..GenerationStats::default()
        };
        Ok(Generation {
            session: self,
            prompt: Some(ids),
            last: None,
            sampler,
            decoder: IncrementalDecoder::new(true),
            text: String::new(),
            emitted: 0,
            options,
            stats,
            finish: None,
        })
    }

    /// Answers a conversation, calling `on_text` with each text delta, and
    /// returns the full answer.
    pub async fn generate(
        &mut self,
        messages: &[ChatMessage],
        options: GenerateOptions,
        mut on_text: impl FnMut(&str),
    ) -> Result<GenerationOutput> {
        let mut generation = self.chat(messages, options)?;
        let mut tokens = Vec::new();
        let mut text = String::new();
        while let Some(step) = generation.next().await? {
            tokens.push(step.token);
            if !step.text.is_empty() {
                on_text(&step.text);
                text.push_str(&step.text);
            }
        }
        Ok(GenerationOutput {
            text,
            tokens,
            finish: generation.finish_reason(),
            stats: generation.stats(),
        })
    }
}

/// Result of [`Session::generate`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationOutput {
    /// The generated text (stop token and stop string excluded).
    pub text: String,
    /// Every sampled id, the final stop token included.
    pub tokens: Vec<u32>,
    /// Why generation ended.
    pub finish: Option<FinishReason>,
    /// Token counts.
    pub stats: GenerationStats,
}

/// An in-progress generation; see [`Generation::next`].
pub struct Generation<'s, B: Backend> {
    session: &'s mut Session<B>,
    /// Prompt not yet fed (until the first step).
    prompt: Option<Vec<u32>>,
    /// Last sampled token, fed at the next step.
    last: Option<u32>,
    sampler: Sampler,
    decoder: IncrementalDecoder,
    /// Everything decoded so far.
    text: String,
    /// Bytes of `text` already returned.
    emitted: usize,
    options: GenerateOptions,
    stats: GenerationStats,
    finish: Option<FinishReason>,
}

impl<B: Backend> Generation<'_, B> {
    /// Why generation ended, once it has.
    pub fn finish_reason(&self) -> Option<FinishReason> {
        self.finish
    }

    /// Token counts so far.
    pub fn stats(&self) -> GenerationStats {
        self.stats
    }

    /// Runs the model once and samples the next token. Returns `None` after
    /// the step that carried a [`Step::finish`] reason.
    pub async fn next(&mut self) -> Result<Option<Step>> {
        if self.finish.is_some() || self.options.max_new_tokens == 0 {
            self.finish.get_or_insert(FinishReason::MaxTokens);
            return Ok(None);
        }
        let model = Rc::clone(&self.session.model);
        let state = &mut self.session.state;
        let logits = if let Some(prompt) = self.prompt.take() {
            if prompt.len() > state.capacity() {
                self.finish = Some(FinishReason::ContextFull);
                return Ok(None);
            }
            let start = reuse_prefix(&model.model, state, &prompt);
            self.stats.reused_tokens = start;
            model.model.forward_tensor(state, &prompt[start..], start)?
        } else {
            let token = self
                .last
                .ok_or_else(|| ModelError::State("generation has no pending token".to_owned()))?;
            if state.len() >= state.capacity() {
                // `token` was already returned; there is nothing left to run.
                self.finish = Some(FinishReason::ContextFull);
                return Ok(None);
            }
            let start = state.len();
            model.model.forward_tensor(state, &[token], start)?
        };

        // Greedy and top-k sampling only need the best few logits, which
        // the backend selects itself (a GPU then returns a few ids instead
        // of the whole vocabulary).
        let b = model.model.backend();
        let token = match self.sampler.candidates_needed() {
            Some(k) => {
                let top = b.top_k(&logits, k).await.map_err(backend)?;
                self.sampler
                    .sample_candidates(top.first().map_or(&[], Vec::as_slice))
            }
            None => {
                let mut logits = b.read(&logits).await.map_err(backend)?;
                self.sampler.sample(&mut logits, state.tokens())
            }
        };
        self.last = Some(token);
        self.stats.generated_tokens += 1;

        if !self.options.ignore_stop_tokens && model.is_stop_token(token) {
            self.finish = Some(FinishReason::StopToken);
            let text = self.flush()?;
            return Ok(Some(Step {
                token,
                text,
                finish: self.finish,
            }));
        }

        let delta = self.decoder.push(&model.tokenizer, token)?;
        self.text.push_str(&delta);
        let mut text = self.take_text();
        if self.finish.is_none() && self.stats.generated_tokens >= self.options.max_new_tokens {
            self.finish = Some(FinishReason::MaxTokens);
            text.push_str(&self.flush()?);
        }
        Ok(Some(Step {
            token,
            text,
            finish: self.finish,
        }))
    }

    /// Returns the text that is safe to emit: up to a stop string (which
    /// ends generation) or up to a suffix that could still become one.
    fn take_text(&mut self) -> String {
        let pending = &self.text[self.emitted..];
        // Text before `emitted` cannot start a stop string: possible starts
        // are always held back.
        let found = self
            .options
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| pending.find(s.as_str()))
            .min();
        let end = if let Some(at) = found {
            self.finish = Some(FinishReason::StopString);
            self.emitted + at
        } else {
            // Hold back the longest suffix that is a prefix of a stop string.
            let held = self
                .options
                .stop
                .iter()
                .flat_map(|s| {
                    (1..s.len())
                        .filter(|&n| s.is_char_boundary(n))
                        .map(move |n| &s[..n])
                })
                .filter(|prefix| pending.ends_with(prefix))
                .map(str::len)
                .max()
                .unwrap_or(0);
            self.text.len() - held
        };
        let out = self.text[self.emitted..end].to_owned();
        self.emitted = end;
        out
    }

    /// Drains the decoder and everything held back.
    fn flush(&mut self) -> Result<String> {
        let tail = self.decoder.flush(&self.session.model.tokenizer)?;
        self.text.push_str(&tail);
        if self.finish == Some(FinishReason::StopString) {
            return Ok(String::new());
        }
        let out = self.text[self.emitted..].to_owned();
        self.emitted = self.text.len();
        Ok(out)
    }
}

/// Rewinds `state` to the longest prefix it shares with `prompt` (keeping at
/// least one prompt token to run) and returns that length. Models that cannot
/// rewind are reset instead.
fn reuse_prefix<B: Backend>(model: &TextModel<B>, state: &mut State<B>, prompt: &[u32]) -> usize {
    let common = state
        .tokens()
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count();
    let keep = common.min(prompt.len() - 1);
    if keep == state.len() || model.truncate_state(state, keep) {
        keep
    } else {
        model.reset_state(state);
        0
    }
}
