//! Text generation: a loaded checkpoint ([`LanguageModel`]) and
//! conversations over it ([`Session`]).
//!
//! A [`Session`] owns one [`State`]. Each call renders the whole conversation
//! with the chat template, tokenizes it and reuses the longest prefix already
//! in the state, so a multi-turn chat only prefills the new turn. Models with
//! recurrent layers (LFM2 and LFM3 convolutions, Qwen3.5 Gated DeltaNet,
//! LFM3's sliding-window ring buffers) cannot rewind: when the new prompt
//! diverges inside the cached tokens, their state is recomputed from the
//! latest checkpoint before the divergence (see
//! [`TextModel::truncate_state`]). [`Session::chat`] checkpoints those
//! layers where the history ends (before the generation prompt) and at the
//! end of the prompt, so the next turn resumes there even when the template
//! renders the last answer differently from what was generated (Qwen3 and
//! Qwen3.5 drop the reasoning block, and the empty one their non-thinking
//! prompt ends with).
//!
//! Generation is pull-based: [`Generation::next`] yields one token and the
//! text it completes. Timing is left to the caller (`std::time::Instant`
//! does not exist on `wasm32-unknown-unknown`).
//!
//! [`GenerateOptions`] carries the generation controls: stop strings
//! (matched on the decoded text across token boundaries, never emitted even
//! in part) and stop token ids, sampling with penalties and a seed,
//! per-token log-probabilities, JSON output ([`JsonGrammar`]), a thinking
//! budget, loop detection and context shifting. [`Generation`] adds forced
//! tokens and custom [`LogitsProcessor`]s, and runs long prompts in pieces
//! ([`Generation::prefill`]).
//!
//! Vision-language models take images and videos with the conversation
//! ([`Session::chat_with_media`]): the template renders a placeholder for
//! each image or video part of the messages, the model's processor
//! replaces it with the image's tokens, and the vision encoder's outputs
//! are spliced into the language model's input at those tokens. The cache
//! tells images apart by their pixels, so a later turn reuses the tokens
//! of an image already seen and recomputes from the first image that
//! changed.
//!
//! For callers that pick tokens themselves (scoring, constrained or
//! speculative decoding, external memories), [`Session::score`] and
//! [`Session::step`] run teacher-forced passes and return per-position
//! logits and hidden states, and [`Session::truncate`] /
//! [`Session::reset`] manage the cache. [`Session::fork`],
//! [`Session::snapshot`] and [`Session::score_continuations`] reuse one
//! computed prefix for several continuations.

use std::cell::{OnceCell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;

use serde_json::{Map, Value};
use webslm_core::checkpoint::Checkpoint;
use webslm_core::sampling::{logsumexp, top_logprobs};
use webslm_core::source::read_optional;
use webslm_core::{
    ChatMessage, ChatTemplate, ContentPart, FileRecord, GenerationConfig, IncrementalDecoder,
    JsonGrammar, JsonMatcher, Media, ModelConfig, ProcessorConfig, RecordingSource, RenderOptions,
    Sampler, SamplingParams, TokenLogprob, TokenTable, Tokenizer, WeightSource,
};
use webslm_ops::Backend;

use crate::blocks::Loader;
use crate::controls::{
    ContextShift, LogitsProcessor, LoopDetection, ThinkingBudget, ThinkingTracker,
};
use crate::error::{ModelError, Result, backend};
use crate::mtp::MtpDrafter;
use crate::prefix_cache::{self, PrefixCache};
use crate::speculative::{Controller, CostProfile, Drafter, MTP_FLOOR, Speculative, now_ms};
use crate::text::{
    ForwardOptions, ForwardOutput, LoadOptions, Logits, MediaSpan, State, StateCheckpoint,
    TextModel,
};
use crate::vision::{MediaKind, MediaOptions, PreparedMedia, VisionModel};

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
    /// The vision encoder and processor of a vision-language checkpoint
    /// (boxed: text-only models are the common case).
    pub vision: Option<Box<VisionModel<B>>>,
    /// The template of conversations with videos, when the processor
    /// replaces the checkpoint's (SmolVLM's renders no video parts).
    video_template: Option<ChatTemplate>,
    /// The bytes of every token, built on first use by constrained decoding.
    token_table: OnceCell<TokenTable>,
    /// Measured cost of forward passes by width, for speculative decoding
    /// ([`Speculative::Auto`]).
    costs: RefCell<CostProfile>,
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
        crate::decision::lm_scoring_temperatures(&config)?;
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
        stop_tokens.extend(crate::family::text_config(&config)?.eos_token_ids);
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
        let vision = if options.vision && crate::vision::has_vision(&config) {
            let mut files = Vec::new();
            for name in ["preprocessor_config.json", "processor_config.json"] {
                files.extend(read_optional(&source, name).await?);
            }
            let processor =
                ProcessorConfig::from_files(&files.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
            let video = read_optional(&source, "video_preprocessor_config.json")
                .await?
                .map(|bytes| ProcessorConfig::from_files(&[&bytes]))
                .transpose()?;
            let loader = Loader {
                checkpoint: &checkpoint,
                backend: model.backend(),
                format: crate::memory::embedding_format(options),
                transform: None,
                cache: options.weight_cache.as_deref(),
            };
            let vision = VisionModel::load(&config, &processor, video.as_ref(), &loader).await?;
            if let Some(v) = &vision
                && v.out_features() != model.hidden_size()
            {
                return Err(ModelError::Weights(format!(
                    "the vision projection yields {} values, the language model takes {}",
                    v.out_features(),
                    model.hidden_size()
                )));
            }
            model
                .backend()
                .synchronize()
                .await
                .map_err(crate::error::backend)?;
            vision.map(Box::new)
        } else {
            None
        };
        drop(checkpoint);
        let video_template = match vision.as_deref().and_then(VisionModel::video_chat_template) {
            Some(source) => Some(ChatTemplate::new(
                source,
                chat_template
                    .as_ref()
                    .map(|t| t.special_tokens().clone())
                    .unwrap_or_default(),
            )?),
            None => None,
        };
        Ok(Self {
            model,
            tokenizer,
            chat_template,
            stop_tokens,
            generation_config,
            config,
            files: source.records(),
            vision,
            video_template,
            token_table: OnceCell::new(),
            costs: RefCell::new(CostProfile::default()),
        })
    }

    /// Whether the model takes images (and videos) with its prompts.
    pub fn is_vision_language(&self) -> bool {
        self.vision.is_some()
    }

    /// Renders a conversation whose messages hold image or video parts,
    /// with `media` (one per part, in order): the template's placeholders
    /// are replaced by the processor's prompts and the result tokenized.
    /// The returned prompt carries the preprocessed media, encoded when a
    /// generation reaches them.
    pub fn media_prompt(
        &self,
        messages: &[ChatMessage],
        media: &[Media],
        kwargs: &Map<String, Value>,
        options: &MediaOptions,
    ) -> Result<MediaPrompt> {
        let kinds: Vec<MediaKind> = messages
            .iter()
            .flat_map(|m| &m.parts)
            .filter_map(|p| match p {
                ContentPart::Image => Some(MediaKind::Image),
                ContentPart::Video => Some(MediaKind::Video),
                ContentPart::Text(_) => None,
            })
            .collect();
        let given: Vec<MediaKind> = media
            .iter()
            .map(|m| match m {
                Media::Image(_) => MediaKind::Image,
                Media::Video(_) => MediaKind::Video,
            })
            .collect();
        if kinds != given {
            return Err(webslm_core::Error::Media(format!(
                "the messages hold {} image and {} video parts, {} images and {} videos were given (in the same order)",
                kinds.iter().filter(|k| **k == MediaKind::Image).count(),
                kinds.iter().filter(|k| **k == MediaKind::Video).count(),
                given.iter().filter(|k| **k == MediaKind::Image).count(),
                given.iter().filter(|k| **k == MediaKind::Video).count(),
            ))
            .into());
        }
        let vision = self.vision.as_ref().ok_or_else(|| {
            webslm_core::Error::Media(format!(
                "{} does not take images or videos",
                self.config.model_type
            ))
        })?;
        if given.contains(&MediaKind::Video) && !vision.supports_video() {
            return Err(webslm_core::Error::Media(format!(
                "{} takes images, not videos",
                self.config.model_type
            ))
            .into());
        }
        let prepared = media
            .iter()
            .map(|m| vision.prepare(m, options))
            .collect::<Result<Vec<_>>>()?;
        let rendered = self.render_with(messages, kwargs, true)?;
        let text = vision.expand_prompt(&rendered, &prepared)?;
        let ids = self.tokenizer.encode(&text, false)?;
        let spans = self.place_media(vision, &ids, &prepared)?;
        Ok(MediaPrompt {
            ids,
            spans,
            media: prepared,
        })
    }

    /// Finds the runs of each medium's tokens in `ids`, in order, and
    /// computes their positions.
    fn place_media(
        &self,
        vision: &VisionModel<B>,
        ids: &[u32],
        prepared: &[PreparedMedia],
    ) -> Result<Vec<PromptSpan>> {
        let media_ids = vision.media_token_ids();
        let is_media = |id: &u32| media_ids.contains(id);
        let mut spans = Vec::new();
        let mut at = 0;
        for (m, media) in prepared.iter().enumerate() {
            for (run, &len) in media.runs().iter().enumerate() {
                let start = ids[at..]
                    .iter()
                    .position(is_media)
                    .map(|p| at + p)
                    .filter(|&start| {
                        start + len <= ids.len() && ids[start..start + len].iter().all(is_media)
                    })
                    .ok_or_else(|| {
                        ModelError::State(format!(
                            "the tokenized prompt does not hold the {len} image tokens of run {run} of medium {}",
                            m + 1
                        ))
                    })?;
                spans.push(PromptSpan {
                    start,
                    len,
                    key: media.run_key(run),
                    media: m,
                    run,
                    positions: None,
                    delta: 0,
                });
                at = start + len;
            }
        }
        if ids[at..].iter().any(is_media) {
            return Err(ModelError::State(
                "the prompt holds more image tokens than its images produce".to_owned(),
            ));
        }
        if self.model.uses_mrope() {
            let mut shift = 0i64;
            for span in &mut spans {
                let start = span.start as i64 + shift;
                if let Some((positions, delta)) =
                    vision.mrope_positions(&prepared[span.media], span.run, start)
                {
                    span.positions = Some(positions);
                    span.delta = delta;
                    shift += delta;
                }
            }
        }
        Ok(spans)
    }

    /// Renders a conversation with the chat template, ending with the
    /// header of a new assistant turn.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        kwargs: &Map<String, Value>,
    ) -> Result<String> {
        self.render_with(messages, kwargs, true)
    }

    /// Renders a conversation with the template that fits it (see
    /// `video_template`).
    fn render_with(
        &self,
        messages: &[ChatMessage],
        kwargs: &Map<String, Value>,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let has_video = messages.iter().any(|m| m.video_count() > 0);
        let template = self
            .video_template
            .as_ref()
            .filter(|_| has_video)
            .or(self.chat_template.as_ref())
            .ok_or(ModelError::NoChatTemplate)?;
        let options = RenderOptions {
            add_generation_prompt,
            kwargs: kwargs.clone(),
            now_unix_secs: None,
        };
        Ok(template.render(messages, &options)?)
    }

    /// Whether `id` ends generation.
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_tokens.binary_search(&id).is_ok()
    }

    /// The bytes of every token, for constrained decoding (built once, on
    /// first use).
    pub fn token_table(&self) -> &TokenTable {
        self.token_table.get_or_init(|| {
            // Every id the model can produce.
            let len = self.tokenizer.vocab_size().max(self.model.vocab_size());
            TokenTable::new(self.tokenizer.token_bytes_up_to(len))
        })
    }

    /// The fingerprint of this model for a [`PrefixCache`]: `parts` name
    /// what the caller knows and the model cannot see (the repository and
    /// revision or the weights' path and modification time, deterministic
    /// kernels, activations, the device), followed by what the model
    /// knows: its architecture, backend, weight format, KV storage,
    /// context length, and the hashes of its configuration, tokenizer and
    /// template files.
    pub fn prefix_fingerprint<S: AsRef<str>>(&self, parts: &[S]) -> [u8; 32] {
        let model = &self.model;
        let mut all: Vec<String> = parts.iter().map(|p| p.as_ref().to_owned()).collect();
        all.push(format!(
            "architecture={:?} backend={} weights={:?} kv={:?} context={} hidden={} vocab={} layers={}",
            model.architecture(),
            model.backend().name(),
            model.weight_format(),
            model.kv_cache_options(),
            model.context_length(),
            model.hidden_size(),
            model.vocab_size(),
            model.layers().len(),
        ));
        for file in &self.files {
            if let Some(sha) = &file.sha256 {
                all.push(format!("{}={sha}", file.file));
            }
        }
        prefix_cache::fingerprint(&all)
    }

    /// Natural boundaries of a chat prompt for a [`PrefixCache`]: the end
    /// of the system prompt and of the history before the generation
    /// prompt (see [`Session::chat`]), when the prompt `ids` starts with
    /// them.
    pub fn prefix_marks(
        &self,
        messages: &[ChatMessage],
        kwargs: &Map<String, Value>,
        ids: &[u32],
    ) -> Vec<usize> {
        let system = self.system_prompt_tokens(messages, kwargs, ids);
        let mut marks: Vec<usize> = self
            .history_len(messages, kwargs, ids, None)
            .into_iter()
            .chain((system > 0).then_some(system))
            .collect();
        marks.sort_unstable();
        marks.dedup();
        marks
    }

    /// Length of the conversation rendered without the generation prompt,
    /// when it is a strict prefix of `prompt`: the part the next turn of a
    /// chat re-sends unchanged (the generation prompt, and the answer as
    /// generated, may be rendered differently in the history).
    fn history_len(
        &self,
        messages: &[ChatMessage],
        kwargs: &Map<String, Value>,
        prompt: &[u32],
        media: Option<&[PreparedMedia]>,
    ) -> Option<usize> {
        let mut text = self.render_with(messages, kwargs, false).ok()?;
        if let (Some(media), Some(vision)) = (media, &self.vision) {
            text = vision.expand_prompt(&text, media).ok()?;
        }
        let ids = self.tokenizer.encode(&text, false).ok()?;
        (!ids.is_empty() && ids.len() < prompt.len() && prompt.starts_with(&ids))
            .then_some(ids.len())
    }

    /// Number of leading prompt tokens taken by the system message of
    /// `messages` (`0` without one, or when the template cannot render it
    /// alone).
    fn system_prompt_tokens(
        &self,
        messages: &[ChatMessage],
        kwargs: &Map<String, Value>,
        prompt: &[u32],
    ) -> usize {
        let (Some(template), Some(first)) = (&self.chat_template, messages.first()) else {
            return 0;
        };
        if first.role != "system" {
            return 0;
        }
        let options = RenderOptions {
            add_generation_prompt: false,
            kwargs: kwargs.clone(),
            now_unix_secs: None,
        };
        let Ok(text) = template.render(std::slice::from_ref(first), &options) else {
            return 0;
        };
        let Ok(ids) = self.tokenizer.encode(&text, false) else {
            return 0;
        };
        ids.iter().zip(prompt).take_while(|(a, b)| a == b).count()
    }
}

/// A run of image or video tokens of a prompt.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PromptSpan {
    start: usize,
    len: usize,
    key: u64,
    /// Index of the medium in [`MediaPrompt::media`], and of the run in
    /// its runs.
    media: usize,
    run: usize,
    positions: Option<Vec<u32>>,
    delta: i64,
}

/// A tokenized prompt with images or videos (see
/// [`LanguageModel::media_prompt`]).
pub struct MediaPrompt {
    /// The prompt's token ids, image tokens included.
    pub ids: Vec<u32>,
    spans: Vec<PromptSpan>,
    media: Vec<PreparedMedia>,
}

impl MediaPrompt {
    /// `(start, len)` of each run of image or video tokens.
    pub fn runs(&self) -> Vec<(usize, usize)> {
        self.spans.iter().map(|s| (s.start, s.len)).collect()
    }

    /// The preprocessed images and videos, in order.
    pub fn media(&self) -> &[PreparedMedia] {
        &self.media
    }
}

/// Options of a generation.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Largest number of tokens to generate (forced tokens included).
    pub max_new_tokens: usize,
    /// How tokens are picked.
    pub sampling: SamplingParams,
    /// Strings that end generation; they are not included in the output,
    /// and text that could be the start of one is held back until it no
    /// longer can.
    pub stop: Vec<String>,
    /// Token ids that end generation, on top of the checkpoint's own stop
    /// tokens (left out of the text like them). They apply even with
    /// `ignore_stop_tokens`.
    pub stop_tokens: Vec<u32>,
    /// Extra chat template variables (e.g. `enable_thinking`).
    pub template_kwargs: Map<String, Value>,
    /// Keep going past the checkpoint's stop tokens (used to compare with
    /// reference implementations).
    pub ignore_stop_tokens: bool,
    /// Per-token log-probabilities: `None` for none, `Some(n)` for the
    /// chosen token's and those of the `n` most likely tokens
    /// ([`Step::logprob`], [`Step::top_logprobs`]).
    pub logprobs: Option<usize>,
    /// Constrain the output to JSON documents of this grammar (see
    /// [`JsonGrammar`]). A reasoning block (`<think>…</think>`) before the
    /// document, opened by the prompt or by the first token, is left
    /// unconstrained. Generation ends as soon as the
    /// document is closed ([`FinishReason::Complete`]).
    pub json: Option<Arc<JsonGrammar>>,
    /// Cap on the tokens of a reasoning block.
    pub thinking_budget: Option<ThinkingBudget>,
    /// Stop when the output repeats itself ([`FinishReason::Loop`]).
    pub loop_detection: Option<LoopDetection>,
    /// Drop the oldest tokens when the context is full instead of stopping.
    pub context_shift: Option<ContextShift>,
    /// Draft-free speculative decoding (see [`crate::speculative`]): the
    /// same tokens, several per forward pass when the drafted ones are
    /// confirmed. Steps that need every logit (log-probabilities, logits
    /// processors, a JSON constraint) and forced tokens run one at a time.
    pub speculative: Speculative,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            sampling: SamplingParams::greedy(),
            stop: Vec::new(),
            stop_tokens: Vec::new(),
            template_kwargs: Map::new(),
            ignore_stop_tokens: false,
            logprobs: None,
            json: None,
            thinking_budget: None,
            loop_detection: None,
            context_shift: None,
            speculative: Speculative::Off,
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
    /// The JSON document of [`GenerateOptions::json`] is complete.
    Complete,
    /// The output repeated itself ([`GenerateOptions::loop_detection`]).
    Loop,
    /// The caller stopped the generation ([`Generation::abort`], or a
    /// callback of [`Session::generate_with`]).
    Aborted,
}

/// One generated token.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// The id, sampled or forced.
    pub token: u32,
    /// Text completed by this token (may be empty while a multi-byte
    /// character is incomplete, or held back while it may start a stop
    /// string).
    pub text: String,
    /// Characters (Unicode code points, not bytes) of text decoded before
    /// this token: where its own text starts, even when `text` holds that of
    /// earlier tokens, or comes later.
    pub text_offset: usize,
    /// Set on the last step.
    pub finish: Option<FinishReason>,
    /// Log-probability of `token` under the model's distribution (before
    /// penalties, temperature and constraints), when
    /// [`GenerateOptions::logprobs`] asks for it.
    pub logprob: Option<f32>,
    /// The most likely tokens at this position, most likely first.
    pub top_logprobs: Vec<TokenLogprob>,
    /// Whether the token was forced (thinking budget,
    /// [`Generation::force_tokens`]) rather than sampled.
    pub forced: bool,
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
    /// Tokens dropped by context shifting ([`GenerateOptions::context_shift`]).
    pub dropped_tokens: usize,
    /// Speculative passes (each verifying drafted tokens) run
    /// ([`GenerateOptions::speculative`]).
    pub speculative_passes: usize,
    /// Tokens drafted and verified by speculative passes.
    pub drafted_tokens: usize,
    /// Drafted tokens the model confirmed: `accepted_tokens /
    /// drafted_tokens` is the acceptance rate.
    pub accepted_tokens: usize,
    /// Kernel dispatches recorded to produce the tokens after the first,
    /// on a GPU backend ([`Backend::dispatches`]; `None` elsewhere):
    /// `decode_dispatches / (generated_tokens - 1)` is the number of
    /// dispatches per decoded token.
    pub decode_dispatches: Option<u64>,
    /// Prompt tokens loaded from the prefix cache ([`Session::set_prefix_cache`]),
    /// included in [`GenerationStats::reused_tokens`].
    pub restored_tokens: usize,
}

/// A copy of a session's state, taken by [`Session::snapshot`].
pub struct Snapshot<B: Backend> {
    state: State<B>,
}

impl<B: Backend> Snapshot<B> {
    /// The tokens the snapshot holds.
    pub fn tokens(&self) -> &[u32] {
        self.state.tokens()
    }
}

/// A conversation with a model.
pub struct Session<B: Backend> {
    model: Rc<LanguageModel<B>>,
    state: State<B>,
    prefix_cache: Option<PrefixCache>,
}

impl<B: Backend> Session<B> {
    /// A session with an empty state.
    pub fn new(model: Rc<LanguageModel<B>>) -> Result<Self> {
        let state = model.model.new_state()?;
        Ok(Self {
            model,
            state,
            prefix_cache: None,
        })
    }

    /// Loads prompt prefixes from `cache` and stores them there (see
    /// [`crate::prefix_cache`]); `None` turns that off. A generation looks
    /// for the longest stored unit that is a prefix of its prompt and
    /// longer than what the session already holds, and stores units at
    /// the boundaries of its prompt as it runs it.
    pub fn set_prefix_cache(&mut self, cache: Option<PrefixCache>) {
        self.prefix_cache = cache;
    }

    /// The prefix cache, if one is set.
    pub fn prefix_cache(&self) -> Option<&PrefixCache> {
        self.prefix_cache.as_ref()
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
    /// layers (see [`TextModel::has_recurrent_state`]) recompute their state
    /// for those positions, a prefill of `len` tokens; the error case is a
    /// failure of that recomputation, which leaves the cache empty. With KV
    /// eviction, positions before the last eviction cannot be rewound to:
    /// the cache is emptied and an error returned.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if self.model.model.truncate_state(&mut self.state, len) {
            Ok(())
        } else {
            Err(ModelError::State(format!(
                "recomputing the recurrent state for {len} positions failed; the cache was reset"
            )))
        }
    }

    /// A new session holding a copy of this one's cache: both continue
    /// independently from the same computed prefix. Fails on backends that
    /// cannot copy caches.
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            model: Rc::clone(&self.model),
            state: self.model.model.copy_state(&self.state)?,
            prefix_cache: self.prefix_cache.clone(),
        })
    }

    /// A copy of the cache, to [`restore`](Session::restore) later.
    pub fn snapshot(&self) -> Result<Snapshot<B>> {
        Ok(Snapshot {
            state: self.model.model.copy_state(&self.state)?,
        })
    }

    /// Puts back the cache of a [`Snapshot`] (which stays usable).
    pub fn restore(&mut self, snapshot: &Snapshot<B>) -> Result<()> {
        let computed = self.state.computed();
        self.state = self.model.model.copy_state(&snapshot.state)?;
        self.state.set_computed(computed);
        Ok(())
    }

    /// Context shift: drops `drop` cached positions after the first `keep`
    /// and recomputes the ones after them, so the cache holds
    /// `len - drop` positions (the kept start, then the most recent tokens).
    /// Attention models rewind to `keep` and recompute the rest; models
    /// with recurrent layers recompute everything.
    pub async fn shift_context(&mut self, keep: usize, drop: usize) -> Result<()> {
        let tokens = self.state.tokens().to_vec();
        let keep = keep.min(tokens.len());
        let drop = drop.min(tokens.len() - keep);
        if drop == 0 {
            return Ok(());
        }
        let mut kept = tokens[..keep].to_vec();
        kept.extend_from_slice(&tokens[keep + drop..]);
        // KV eviction may leave fewer positions than asked (see
        // `TextModel::truncate_state`).
        let start = if self.model.model.truncate_state(&mut self.state, keep) {
            self.state.len()
        } else {
            self.reset();
            0
        };
        if kept.len() > start {
            let options = ForwardOptions {
                logits: Logits::None,
                hidden_states: Vec::new(),
            };
            self.score(&kept[start..], &options).await?;
        }
        Ok(())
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

    /// Teacher-forced pass over a prompt with images or videos (see
    /// [`LanguageModel::media_prompt`]): reuses the cached prefix (its
    /// images included), encodes the images after it and runs the rest.
    /// Returns the first position run and what `options` asks for, the
    /// rows of every position from there on.
    pub async fn score_media(
        &mut self,
        prompt: &MediaPrompt,
        options: &ForwardOptions,
    ) -> Result<(usize, ForwardOutput)> {
        if prompt.ids.is_empty() {
            return Err(ModelError::State("empty prompt".to_owned()));
        }
        let model = Rc::clone(&self.model);
        let spans: Vec<(usize, usize, u64)> = prompt
            .spans
            .iter()
            .map(|s| (s.start, s.len, s.key))
            .collect();
        let start = reuse_prefix(&model.model, &mut self.state, &prompt.ids, &spans);
        register_media(&model, &mut self.state, prompt, start)?;
        let out = model
            .model
            .forward_with(&mut self.state, &prompt.ids[start..], start, options)
            .await?;
        Ok((start, out))
    }

    /// One decode step with a token chosen by the caller: `score` of a
    /// single id.
    pub async fn step(&mut self, id: u32, options: &ForwardOptions) -> Result<ForwardOutput> {
        self.score(&[id], options).await
    }

    /// Log-probabilities of several continuations of one prefix: entry `i`
    /// holds, for each token of `continuations[i]`, its log-probability
    /// given the prefix and the tokens before it.
    ///
    /// The prefix runs through the model once (not at all, but for its last
    /// token, when the cache already holds it); each continuation then runs
    /// from the cached prefix, which is restored after it (rewinding
    /// attention caches, or from a copy for models with recurrent layers).
    /// The session ends up holding the prefix.
    pub async fn score_continuations(
        &mut self,
        prefix: &[u32],
        continuations: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>> {
        if prefix.is_empty() {
            return Err(ModelError::State("the prefix is empty".to_owned()));
        }
        let longest = continuations.iter().map(Vec::len).max().unwrap_or(0);
        let capacity = self.state.capacity();
        if prefix.len() + longest.saturating_sub(1) > capacity {
            return Err(ModelError::State(format!(
                "the prefix and the longest continuation need {} positions; the context holds {capacity}",
                prefix.len() + longest.saturating_sub(1)
            )));
        }
        let model = Rc::clone(&self.model);
        // Images already in the cache count as part of the prefix.
        let spans: Vec<(usize, usize, u64)> = self
            .state
            .media()
            .iter()
            .filter(|m| m.end() <= prefix.len())
            .map(|m| (m.start, m.len, m.key))
            .collect();
        let start = reuse_prefix(&model.model, &mut self.state, prefix, &spans);
        let last = model
            .model
            .forward_with(
                &mut self.state,
                &prefix[start..],
                start,
                &ForwardOptions::default(),
            )
            .await?
            .logits
            .unwrap_or_default();
        let first_lse = logsumexp(&last);
        // States that cannot rewind (recurrent layers, KV eviction, positions
        // of the prefix that a continuation quantizes) are restored from a
        // copy.
        let kv = model.model.kv_cache_options();
        let quantizes = kv.quantized_len(prefix.len() + longest.saturating_sub(1))
            > kv.quantized_len(prefix.len());
        let snapshot = if model.model.has_recurrent_state()
            || model.model.kv_eviction().is_some()
            || quantizes
        {
            Some(model.model.copy_state(&self.state)?)
        } else {
            None
        };
        let vocab = model.model.vocab_size();
        let logprob = |row: &[f32], lse: f32, id: u32| {
            row.get(id as usize).map_or(f32::NEG_INFINITY, |&v| v - lse)
        };
        let mut scores = Vec::with_capacity(continuations.len());
        for continuation in continuations {
            let Some(&first) = continuation.first() else {
                scores.push(Vec::new());
                continue;
            };
            let mut values = vec![logprob(&last, first_lse, first)];
            if continuation.len() > 1 {
                let all = ForwardOptions {
                    logits: Logits::All,
                    hidden_states: Vec::new(),
                };
                let out = model
                    .model
                    .forward_with(
                        &mut self.state,
                        &continuation[..continuation.len() - 1],
                        prefix.len(),
                        &all,
                    )
                    .await?
                    .logits
                    .unwrap_or_default();
                for (row, &id) in out.chunks_exact(vocab).zip(&continuation[1..]) {
                    values.push(logprob(row, logsumexp(row), id));
                }
                match &snapshot {
                    Some(snapshot) => {
                        let computed = self.state.computed();
                        self.state = model.model.copy_state(snapshot)?;
                        self.state.set_computed(computed);
                    }
                    None => {
                        model.model.truncate_state(&mut self.state, prefix.len());
                    }
                }
            }
            scores.push(values);
        }
        Ok(scores)
    }

    /// Starts answering a conversation (the last message is usually from the
    /// user). Earlier turns already in the cache are not recomputed.
    pub fn chat(
        &mut self,
        messages: &[ChatMessage],
        options: GenerateOptions,
    ) -> Result<Generation<'_, B>> {
        self.chat_with_media(messages, &[], &MediaOptions::default(), options)
    }

    /// Starts answering a conversation whose messages hold image or video
    /// parts (see [`ChatMessage::with_parts`]): `media` holds one image or
    /// video per part, in order. Images are encoded when the generation
    /// reaches them, and images of earlier turns still in the cache are
    /// not encoded again.
    pub fn chat_with_media(
        &mut self,
        messages: &[ChatMessage],
        media: &[Media],
        media_options: &MediaOptions,
        options: GenerateOptions,
    ) -> Result<Generation<'_, B>> {
        let has_parts = messages
            .iter()
            .any(|m| m.image_count() + m.video_count() > 0);
        let media_prompt = if has_parts || !media.is_empty() {
            Some(self.model.media_prompt(
                messages,
                media,
                &options.template_kwargs,
                media_options,
            )?)
        } else {
            None
        };
        let ids = match &media_prompt {
            Some(prompt) => prompt.ids.clone(),
            None => {
                let prompt = self.model.render_chat(messages, &options.template_kwargs)?;
                self.model.tokenizer.encode(&prompt, false)?
            }
        };
        let checkpoints = if self.model.model.has_recurrent_state() {
            self.model
                .history_len(
                    messages,
                    &options.template_kwargs,
                    &ids,
                    media_prompt.as_ref().map(|p| p.media.as_slice()),
                )
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };

        let keep = match options.context_shift {
            Some(ContextShift { keep: Some(keep) }) => keep,
            Some(ContextShift { keep: None }) => {
                self.model
                    .system_prompt_tokens(messages, &options.template_kwargs, &ids)
            }
            None => 0,
        };
        let marks = if self.prefix_cache.is_some() && media_prompt.is_none() {
            self.model
                .prefix_marks(messages, &options.template_kwargs, &ids)
        } else {
            Vec::new()
        };
        let mut generation = self.start(ids, options, keep, checkpoints)?;
        generation.media = media_prompt;
        generation.prefix_marks = marks;
        Ok(generation)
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
        let keep = options.context_shift.and_then(|s| s.keep).unwrap_or(0);
        self.start(ids, options, keep, Vec::new())
    }

    fn start(
        &mut self,
        ids: Vec<u32>,
        options: GenerateOptions,
        shift_keep: usize,
        checkpoints: Vec<usize>,
    ) -> Result<Generation<'_, B>> {
        if ids.is_empty() {
            return Err(ModelError::State("empty prompt".to_owned()));
        }
        let model = Rc::clone(&self.model);
        let sampler = Sampler::new(options.sampling.clone());
        let stats = GenerationStats {
            prompt_tokens: ids.len(),
            ..GenerationStats::default()
        };
        // Reasoning blocks are tracked for the budget, and to leave them out
        // of a JSON constraint (for models that know `<think>`).
        let thinking = match &options.thinking_budget {
            Some(budget) => Some((
                budget.open.clone(),
                budget.close.clone(),
                Some(budget.max_tokens),
            )),
            None if options.json.is_some() && model.tokenizer.token_to_id("<think>").is_some() => {
                Some(("<think>".to_owned(), "</think>".to_owned(), None))
            }
            None => None,
        };
        let (thinking, think_open) = match thinking {
            Some((open, close, budget)) => {
                let tail = &ids[ids.len().saturating_sub(16)..];
                let tail = model.tokenizer.decode(tail, false)?;
                // A single-token open tag may start a JSON-constrained output.
                let open_ids = model.tokenizer.encode(&open, false)?;
                let open_id = match open_ids[..] {
                    [id] => Some(id),
                    _ => None,
                };
                (
                    Some(ThinkingTracker::new(&open, &close, budget, &tail)),
                    open_id,
                )
            }
            None => (None, None),
        };
        let json = options
            .json
            .as_ref()
            .map(|grammar| JsonMatcher::new(Arc::clone(grammar)));
        // `auto` drafts with the MTP head too when it is loaded.
        let mtp = if options.speculative.uses_mtp()
            || (options.speculative == Speculative::Auto && model.model.has_mtp())
        {
            Some(MtpDrafter::new(&model.model, self.state.capacity())?)
        } else {
            None
        };
        let spec = (!options.speculative.is_off()).then(|| Speculation {
            controller: Controller::new(options.speculative),
            drafter: None,
            mtp,
            mtp_expected: None,
            queue: VecDeque::new(),
            rewind_sampler: None,
            checkpoint: None,
            stale: false,
        });
        Ok(Generation {
            session: self,
            prompt: Some(ids),
            prefilled: None,
            last: None,
            sampler,
            decoder: IncrementalDecoder::new(true),
            text: String::new(),
            text_chars: 0,
            emitted: 0,
            options,
            stats,
            first_dispatches: 0,
            finish: None,
            generated: Vec::new(),
            forced: VecDeque::new(),
            processors: Vec::new(),
            json,
            allowed: Vec::new(),
            thinking,
            think_open,
            shift_keep,
            checkpoints,
            media: None,
            spec,
            prefix_marks: Vec::new(),
            prefix_units: Vec::new(),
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
        self.generate_with(messages, options, |step| {
            if !step.text.is_empty() {
                on_text(&step.text);
            }
            true
        })
        .await
    }

    /// Answers a conversation, calling `on_step` with every token (its id,
    /// text, log-probabilities...). `on_step` returning `false` stops the
    /// generation there ([`FinishReason::Aborted`]): no further token is
    /// computed.
    pub async fn generate_with(
        &mut self,
        messages: &[ChatMessage],
        options: GenerateOptions,
        mut on_step: impl FnMut(&Step) -> bool,
    ) -> Result<GenerationOutput> {
        let mut generation = self.chat(messages, options)?;
        let mut tokens = Vec::new();
        let mut text = String::new();
        while let Some(step) = generation.next().await? {
            tokens.push(step.token);
            text.push_str(&step.text);
            if !on_step(&step) && step.finish.is_none() {
                text.push_str(&generation.abort());
                break;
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

/// The token picked at one step.
#[derive(Debug, Clone)]
struct Picked {
    token: u32,
    logprob: Option<f32>,
    top_logprobs: Vec<TokenLogprob>,
    forced: bool,
}

/// An in-progress generation; see [`Generation::next`].
pub struct Generation<'s, B: Backend> {
    session: &'s mut Session<B>,
    /// Prompt not yet fully fed (until the first step).
    prompt: Option<Vec<u32>>,
    /// Prompt positions in the state, once the cached prefix was reused.
    prefilled: Option<usize>,
    /// Last sampled token, fed at the next step.
    last: Option<u32>,
    sampler: Sampler,
    decoder: IncrementalDecoder,
    /// Everything decoded so far.
    text: String,
    /// Characters in `text`, until the generation ends.
    text_chars: usize,
    /// Bytes of `text` already returned.
    emitted: usize,
    options: GenerateOptions,
    stats: GenerationStats,
    /// [`Backend::dispatches`] when the first token was picked.
    first_dispatches: u64,
    finish: Option<FinishReason>,
    /// The tokens of this generation.
    generated: Vec<u32>,
    /// Tokens to emit next instead of sampling.
    forced: VecDeque<u32>,
    processors: Vec<Box<dyn LogitsProcessor>>,
    json: Option<JsonMatcher>,
    /// Scratch mask of the JSON constraint.
    allowed: Vec<bool>,
    thinking: Option<ThinkingTracker>,
    /// The token opening a reasoning block, when it is a single token.
    think_open: Option<u32>,
    /// Leading positions context shifting keeps.
    shift_keep: usize,
    /// Prompt positions where layers that cannot rewind are checkpointed
    /// ([`TextModel::checkpoint_state`]), ascending; the end of the prompt
    /// is checkpointed too.
    checkpoints: Vec<usize>,
    /// The images and videos of the prompt, until their embeddings are
    /// registered with the state.
    media: Option<MediaPrompt>,
    /// Speculative decoding, when on.
    spec: Option<Speculation<B>>,
    /// Natural boundaries of the prompt (end of the system prompt, of the
    /// history) for the prefix cache.
    prefix_marks: Vec<usize>,
    /// Prompt positions where the state is stored in the prefix cache,
    /// ascending (planned once the cached prefix is known).
    prefix_units: Vec<usize>,
}

/// The speculative decoding of a generation.
struct Speculation<B: Backend> {
    controller: Controller,
    /// Built at the first decode step, from the state's tokens.
    drafter: Option<Drafter>,
    /// The multi-token prediction drafter ([`Speculative::Mtp`]), which
    /// replaces the n-gram one.
    mtp: Option<MtpDrafter<B>>,
    /// When the MTP head drafted the planned window: the tokens it
    /// expected to be accepted (the sum of the products of its
    /// probabilities).
    mtp_expected: Option<f64>,
    /// Tokens a pass confirmed, not yet returned, each with the sampler
    /// as it was after picking it. The state holds the positions of all
    /// of them but the last, so it runs `queue.len()` positions ahead of
    /// a plain generation.
    queue: VecDeque<(Picked, Sampler)>,
    /// The sampler after the last token returned from a pass.
    ///
    /// A generation that ends, is aborted or gets forced tokens drops the
    /// queue and rewinds the state; one dropped while tokens are queued
    /// leaves their positions in the session's cache, which the next
    /// prompt rewinds like any other cached tokens it does not share.
    rewind_sampler: Option<Sampler>,
    /// The layers that cannot rewind, before the pass the queue comes
    /// from.
    checkpoint: Option<StateCheckpoint<B>>,
    /// The queue no longer applies (tokens forced, processors added): it
    /// is dropped at the next step.
    stale: bool,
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

    /// The tokens generated so far.
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    /// Adds a processor run on the logits of every sampled token.
    pub fn add_logits_processor(&mut self, processor: impl LogitsProcessor + 'static) {
        self.processors.push(Box::new(processor));
        self.invalidate_queue();
    }

    /// Makes the next steps emit `ids`, in order, instead of sampling (they
    /// count towards [`GenerateOptions::max_new_tokens`]).
    pub fn force_tokens(&mut self, ids: &[u32]) {
        self.forced.extend(ids);
        if !ids.is_empty() {
            self.invalidate_queue();
        }
    }

    /// [`Generation::force_tokens`] of the tokens of `text`.
    pub fn force_text(&mut self, text: &str) -> Result<()> {
        let ids = self.session.model.tokenizer.encode(text, false)?;
        self.force_tokens(&ids);
        Ok(())
    }

    /// Adds natural boundaries of the prompt (the end of a system prompt,
    /// of a shared preamble) where the session's prefix cache stores the
    /// state, besides the end of the prompt ([`Session::chat`] finds the
    /// boundaries of a conversation itself). Only before the first step.
    pub fn cache_prefix_at(&mut self, positions: &[usize]) {
        if self.prefilled.is_none() {
            self.prefix_marks.extend_from_slice(positions);
        }
    }

    /// Stops the generation ([`FinishReason::Aborted`]) and returns the
    /// text still held back (incomplete characters, a possible start of a
    /// stop string that will now never complete).
    pub fn abort(&mut self) -> String {
        if self.finish.is_some() {
            return String::new();
        }
        self.finish = Some(FinishReason::Aborted);
        let _ = self.drop_queue();
        self.flush().unwrap_or_default()
    }

    /// Checks the prompt against the context and reuses the cached prefix,
    /// once. Returns the prompt positions already in the state, or `None`
    /// when the prompt cannot fit.
    fn prepare(&mut self) -> Result<Option<usize>> {
        if let Some(done) = self.prefilled {
            return Ok(Some(done));
        }
        let Some(prompt) = self.prompt.as_mut() else {
            return Ok(None);
        };
        let state = &mut self.session.state;
        let capacity = state.capacity();
        if prompt.len() > capacity {
            // Dropping tokens would cut through image tokens.
            if self.media.is_some() {
                return Ok(None);
            }
            let keep = self.shift_keep;
            // Keep the start, and the end of the prompt up to half of the
            // room left, so that there is space to answer.
            let target = keep + capacity.saturating_sub(keep) / 2;
            if self.options.context_shift.is_none() || keep + 1 >= target {
                return Ok(None);
            }
            let dropped = prompt.len() - target;
            prompt.drain(keep..keep + dropped);
            self.stats.dropped_tokens += dropped;
            self.checkpoints.retain(|&c| c <= keep);
        }
        let spans: Vec<(usize, usize, u64)> = self
            .media
            .as_ref()
            .map(|m| m.spans.iter().map(|s| (s.start, s.len, s.key)).collect())
            .unwrap_or_default();
        let model = Rc::clone(&self.session.model);
        let start = reuse_prefix(&model.model, state, prompt, &spans);
        if let Some(media) = self.media.take() {
            register_media(&model, state, &media, start)?;
        }
        self.stats.reused_tokens = start;
        self.prefilled = Some(start);
        Ok(Some(start))
    }

    /// [`Generation::prepare`], then, the first time, loads the longest
    /// unit of the prefix cache that extends the reused prefix and plans
    /// where to store the state on the way through the prompt.
    async fn prepare_cached(&mut self) -> Result<Option<usize>> {
        let first = self.prefilled.is_none();
        let has_media = self.media.is_some();
        let Some(mut done) = self.prepare()? else {
            return Ok(None);
        };
        let Some(cache) = self.session.prefix_cache.clone() else {
            return Ok(Some(done));
        };
        let model = Rc::clone(&self.session.model);
        if !first || has_media || model.model.export_blocker(&self.session.state).is_some() {
            return Ok(Some(done));
        }
        let Some(prompt) = self.prompt.as_ref() else {
            return Ok(Some(done));
        };
        let capacity = self.session.state.capacity();
        if let Some(mut state) = cache.lookup(&model.model, prompt, done, capacity).await {
            let len = state.len();
            state.set_computed(self.session.state.computed());
            self.session.state = state;
            self.stats.reused_tokens = len;
            self.stats.restored_tokens = len;
            self.prefilled = Some(len);
            done = len;
        }
        self.prefix_units = cache.units(prompt.len(), &self.prefix_marks, done);
        Ok(Some(done))
    }

    /// Prompt positions where the prefill stops: checkpoints and prefix
    /// cache units, ascending.
    fn stops(&self) -> Vec<usize> {
        let mut stops = self.checkpoints.clone();
        stops.extend_from_slice(&self.prefix_units);
        stops.sort_unstable();
        stops.dedup();
        stops
    }

    /// Runs up to `max_tokens` more prompt tokens through the model, so that
    /// a long prompt can be processed in pieces (to report progress, or to
    /// check for cancellation in between). Returns the prompt positions
    /// done and the prompt length. The last prompt position is left to
    /// [`Generation::next`], which needs its logits; calling `next` directly
    /// runs the whole prompt at once.
    pub async fn prefill(&mut self, max_tokens: usize) -> Result<(usize, usize)> {
        let Some(done) = self.prepare_cached().await? else {
            let total = self.prompt.as_ref().map_or(0, Vec::len);
            return Ok((total, total));
        };
        let Some(prompt) = &self.prompt else {
            return Ok((done, done));
        };
        let end = done.saturating_add(max_tokens).min(prompt.len() - 1);
        let len = prompt.len();
        if end > done {
            self.run_prompt(done, end).await?;
            self.prefilled = Some(end);
        }
        Ok((end.max(done), len))
    }

    /// Runs prompt positions `done..end` without logits, stopping at the
    /// planned checkpoints on the way to take them.
    async fn run_prompt(&mut self, done: usize, end: usize) -> Result<()> {
        if self.prompt.is_none() {
            return Ok(());
        }
        let model = Rc::clone(&self.session.model);
        let mut at = done;
        for stop in self.stops().into_iter().filter(|&c| c > done && c <= end) {
            self.run_silent(&model, at, stop).await?;
            if self.checkpoints.contains(&stop) {
                model.model.checkpoint_state(&mut self.session.state);
            }
            if self.prefix_units.contains(&stop)
                && let Some(cache) = &self.session.prefix_cache
            {
                cache.save(&model.model, &self.session.state).await;
            }
            at = stop;
        }
        if end > at {
            self.run_silent(&model, at, end).await?;
        }
        Ok(())
    }

    /// Runs prompt positions `start..end` without logits, handing their
    /// hidden states to the MTP drafter when there is one.
    async fn run_silent(
        &mut self,
        model: &LanguageModel<B>,
        start: usize,
        end: usize,
    ) -> Result<()> {
        let Some(prompt) = &self.prompt else {
            return Ok(());
        };
        let tokens = &prompt[start..end];
        // With KV eviction the prompt runs in pieces that fit the budget;
        // the head then misses those positions.
        if self.mtp_active() && model.model.evicting().is_none() {
            let options = ForwardOptions {
                logits: Logits::None,
                hidden_states: vec![model.model.layers().len()],
            };
            let out =
                model
                    .model
                    .forward_tensors(&mut self.session.state, tokens, start, &options)?;
            return self.push_hidden(model, start, out.hidden_states.first().map(|h| &h.1));
        }
        let options = ForwardOptions {
            logits: Logits::None,
            hidden_states: Vec::new(),
        };
        model
            .model
            .forward_with(&mut self.session.state, tokens, start, &options)
            .await?;
        Ok(())
    }

    /// Whether the MTP head drafts in this generation.
    fn mtp_active(&self) -> bool {
        self.spec.as_ref().is_some_and(|s| s.mtp.is_some())
    }

    /// Hands the model's last hidden states of positions `start..` to the
    /// MTP drafter.
    fn push_hidden(
        &mut self,
        model: &LanguageModel<B>,
        start: usize,
        hidden: Option<&B::Tensor>,
    ) -> Result<()> {
        match (self.spec.as_mut().and_then(|s| s.mtp.as_mut()), hidden) {
            (Some(mtp), Some(hidden)) => mtp.push(&model.model, start, hidden),
            _ => Ok(()),
        }
    }

    /// Runs `tokens` from position `start` and returns the logits of the
    /// last one, handing the hidden states to the MTP drafter.
    fn forward_last(
        &mut self,
        model: &LanguageModel<B>,
        tokens: &[u32],
        start: usize,
    ) -> Result<B::Tensor> {
        if !self.mtp_active() {
            return model
                .model
                .forward_tensor(&mut self.session.state, tokens, start);
        }
        let options = ForwardOptions {
            logits: Logits::Last,
            hidden_states: vec![model.model.layers().len()],
        };
        let out = model
            .model
            .forward_tensors(&mut self.session.state, tokens, start, &options)?;
        self.push_hidden(model, start, out.hidden_states.first().map(|h| &h.1))?;
        out.logits
            .ok_or_else(|| ModelError::State("no logits computed".to_owned()))
    }

    /// Runs the model once and picks the next token. Returns `None` after
    /// the step that carried a [`Step::finish`] reason.
    pub async fn next(&mut self) -> Result<Option<Step>> {
        if self.finish.is_some() || self.options.max_new_tokens == 0 {
            self.finish.get_or_insert(FinishReason::MaxTokens);
            return Ok(None);
        }
        let model = Rc::clone(&self.session.model);
        if self.spec.as_ref().is_some_and(|s| s.stale) {
            self.drop_queue()?;
        }
        // Tokens confirmed by the last speculative pass come first.
        if let Some(spec) = &mut self.spec
            && let Some((picked, sampler)) = spec.queue.pop_front()
        {
            spec.rewind_sampler = Some(sampler);
            if spec.queue.is_empty() {
                spec.checkpoint = None;
            }
            return self.emit(&model, picked);
        }
        let picked = if self.prompt.is_some() {
            let Some(mut done) = self.prepare_cached().await? else {
                self.finish = Some(FinishReason::ContextFull);
                return Ok(None);
            };
            let last = self
                .prompt
                .as_ref()
                .map_or(0, |p| p.len().saturating_sub(1));
            if let Some(&stop) = self.stops().iter().rfind(|&&c| c > done && c <= last) {
                self.run_prompt(done, stop).await?;
                done = stop;
            }
            let prompt = self.prompt.take().unwrap_or_default();
            // With KV eviction, a prompt longer than the room left runs in
            // pieces that fit the budget, the last position alone keeping
            // its logits on the backend.
            let rest = prompt.len() - done;
            let room = model.model.make_room(&mut self.session.state, rest).await?;
            if room < rest {
                let options = ForwardOptions {
                    logits: Logits::None,
                    hidden_states: Vec::new(),
                };
                let end = prompt.len() - 1;
                model
                    .model
                    .forward_with(&mut self.session.state, &prompt[done..end], done, &options)
                    .await?;
                done = end;
                model.model.make_room(&mut self.session.state, 1).await?;
            }
            let logits = self.forward_last(&model, &prompt[done..], done)?;
            model.model.checkpoint_state(&mut self.session.state);
            self.pick(&model, &logits).await?
        } else {
            let token = self
                .last
                .ok_or_else(|| ModelError::State("generation has no pending token".to_owned()))?;
            let len = self.session.state.len();
            if len >= self.session.state.capacity() {
                // `token` was already returned; make room for it, or stop.
                let keep = self.shift_keep.min(len);
                if !self.can_shift() {
                    self.finish = Some(FinishReason::ContextFull);
                    return Ok(None);
                }
                let drop = ((len - keep) / 2).max(1);
                self.session.shift_context(keep, drop).await?;
                self.stats.dropped_tokens += drop;
                // Positions moved: the head starts over.
                if let Some(mtp) = self.spec.as_mut().and_then(|s| s.mtp.as_mut()) {
                    mtp.reset(model.model.backend());
                }
            }
            model.model.make_room(&mut self.session.state, 1).await?;
            let drafts = self.plan_window(&model).await?;
            let speculated = if drafts.is_empty() {
                None
            } else {
                self.speculate(&model, token, drafts).await?
            };
            match speculated {
                Some(picked) => picked,
                None => self.plain_step(&model, token).await?,
            }
        };
        self.emit(&model, picked)
    }

    /// Whether dropping old tokens can make room in a full context.
    fn can_shift(&self) -> bool {
        let len = self.session.state.len();
        self.options.context_shift.is_some()
            && self.shift_keep.min(len) + 1 < len
            && self.session.state.media().is_empty()
    }

    /// Whether the token just picked is the last one: it cannot be fed, and
    /// no token confirmed ahead is left to hand out.
    fn context_full(&self) -> bool {
        self.session.state.len() >= self.session.state.capacity()
            && self.spec.as_ref().is_none_or(|s| s.queue.is_empty())
            && !self.can_shift()
    }

    /// Hands out a picked token: updates the generation (text, stop
    /// conditions, constraints) and returns its step.
    fn emit(&mut self, model: &LanguageModel<B>, picked: Picked) -> Result<Option<Step>> {
        let step = self.finish_step(model, picked);
        // Tokens confirmed ahead no longer apply once the generation ends
        // or tokens are forced, nor when the JSON constraint starts (they
        // were picked without it, inside a reasoning block).
        if self.finish.is_some() || !self.forced.is_empty() || self.json_active() {
            self.drop_queue()?;
        }
        step
    }

    fn finish_step(&mut self, model: &LanguageModel<B>, picked: Picked) -> Result<Option<Step>> {
        let token = picked.token;
        if let Some(drafter) = self.spec.as_mut().and_then(|s| s.drafter.as_mut()) {
            drafter.push(token);
        }
        self.last = Some(token);
        self.generated.push(token);
        self.stats.generated_tokens += 1;
        if let Some(now) = model.model.backend().dispatches() {
            if self.stats.generated_tokens == 1 {
                self.first_dispatches = now;
            }
            self.stats.decode_dispatches = Some(now - self.first_dispatches);
        }
        for processor in &mut self.processors {
            processor.accept(token)?;
        }

        let is_stop = (!self.options.ignore_stop_tokens && model.is_stop_token(token))
            || self.options.stop_tokens.contains(&token);
        // The output may open with a reasoning block; past its first token,
        // the tag is text of the document.
        let opens_block = self.think_open == Some(token) && self.generated.len() == 1;
        if !is_stop && self.json_active() && !opens_block {
            let table = model.token_table();
            let accepted = self
                .json
                .as_mut()
                .is_some_and(|m| m.accept_token(table, token));
            if !accepted {
                return Err(ModelError::State(format!(
                    "token {token} breaks the JSON constraint"
                )));
            }
        }
        let mut step = Step {
            token,
            text: String::new(),
            text_offset: self.text_chars + self.decoder.held_chars(),
            finish: None,
            logprob: picked.logprob,
            top_logprobs: picked.top_logprobs,
            forced: picked.forced,
        };
        if is_stop {
            self.finish = Some(FinishReason::StopToken);
            step.text = self.flush()?;
            step.finish = self.finish;
            return Ok(Some(step));
        }
        if self.json.is_some()
            && !opens_block
            && let Some(thinking) = &mut self.thinking
        {
            thinking.expect_no_block();
        }

        let delta = self.decoder.push(&model.tokenizer, token)?;
        self.text.push_str(&delta);
        self.text_chars += delta.chars().count();
        if let Some(thinking) = &mut self.thinking
            && thinking.update(&self.text)
        {
            let close = model.tokenizer.encode(&thinking.close_text, false)?;
            self.forced.extend(close);
        }
        step.text = self.take_text();
        if self.finish.is_none() {
            if self.json.as_ref().is_some_and(JsonMatcher::is_finished) {
                self.finish = Some(FinishReason::Complete);
            } else if self
                .options
                .loop_detection
                .is_some_and(|d| d.detect(&self.generated))
            {
                self.finish = Some(FinishReason::Loop);
            } else if self.stats.generated_tokens >= self.options.max_new_tokens {
                self.finish = Some(FinishReason::MaxTokens);
            }
            // Nothing follows the last token that fits either, though it is
            // the next call that stops on the full context.
            if self.finish.is_some() || self.context_full() {
                step.text.push_str(&self.flush()?);
            }
        }
        step.finish = self.finish;
        Ok(Some(step))
    }

    /// Runs the pending `token` alone and picks the next one.
    async fn plain_step(&mut self, model: &LanguageModel<B>, token: u32) -> Result<Picked> {
        let started = self.timing().then(now_ms).flatten();
        let start = self.session.state.len();
        let logits = self.forward_last(model, &[token], start)?;
        let picked = self.pick(model, &logits).await?;
        if let (Some(started), Some(now)) = (started, now_ms()) {
            model.costs.borrow_mut().record(1, now - started);
        }
        Ok(picked)
    }

    /// Whether passes are timed, to choose speculation widths
    /// ([`Speculative::Auto`]).
    fn timing(&self) -> bool {
        self.spec
            .as_ref()
            .is_some_and(|s| s.controller.mode().is_adaptive())
    }

    /// The drafted tokens to verify with the pending one in the next pass;
    /// none for a plain step.
    async fn plan_window(&mut self, model: &LanguageModel<B>) -> Result<Vec<u32>> {
        // Steps that need every logit, or whose token is forced, run alone.
        if self.spec.is_none()
            || !self.forced.is_empty()
            || self.options.logprobs.is_some()
            || !self.processors.is_empty()
            || self.json_active()
        {
            return Ok(Vec::new());
        }
        let state = &self.session.state;
        let len = state.len();
        // Every confirmed token must fit in the tokens left to generate and
        // in the context. Windows stop short of the next KV eviction and of
        // the next int8 or int4 quantization of a KV group, so that both happen at
        // the same positions as without speculation.
        let mut room = self
            .options
            .max_new_tokens
            .saturating_sub(self.stats.generated_tokens + 1)
            .min(state.capacity().saturating_sub(len + 1));
        if let Some(policy) = model.model.evicting() {
            room = room.min(policy.budget.saturating_sub(state.kv_rows() + 1));
        }
        let kv = model.model.kv_cache_options();
        if kv.dtype.is_quantized() {
            let rows = state.kv_rows() + 1;
            let quantized = kv.quantized_len(rows);
            let same = (0..room)
                .take_while(|&n| kv.quantized_len(rows + n + 1) == quantized)
                .count();
            room = room.min(same);
        }
        let Some(spec) = self.spec.as_mut() else {
            return Ok(Vec::new());
        };
        let room = room.min(spec.controller.mode().max_draft());
        if room == 0 {
            return Ok(Vec::new());
        }
        let last = self.last;
        let mode = spec.controller.mode();
        spec.mtp_expected = None;
        // The n-gram drafter's drafts cost nothing: `auto` takes them when
        // they pay off, and asks the MTP head (when loaded) otherwise.
        if !mode.uses_mtp() {
            let drafter = spec.drafter.get_or_insert_with(|| {
                let mut drafter = Drafter::new(state.tokens());
                drafter.extend(last);
                drafter
            });
            let mut drafts = drafter.draft(room);
            let width = spec.controller.width(drafts.len(), &model.costs.borrow());
            if width > 0 || spec.mtp.is_none() {
                drafts.truncate(width);
                return Ok(drafts);
            }
        }
        if let Some(mtp) = spec.mtp.as_mut() {
            let Some(next) = last else {
                return Ok(Vec::new());
            };
            // Adaptive: plain steps are measured first; drafting goes on
            // while the drafts are likely to hold, and the window keeps
            // the drafts that pay off.
            let adaptive = mode.is_adaptive();
            if adaptive && !model.costs.borrow().measured() {
                return Ok(Vec::new());
            }
            let calibration = spec.controller.mtp_calibration();
            let more = |all: f64| !adaptive || calibration * all >= MTP_FLOOR;
            let options = &self.options;
            let stops = |t: u32| {
                (!options.ignore_stop_tokens && model.is_stop_token(t))
                    || options.stop_tokens.contains(&t)
            };
            let drafted = mtp
                .draft(&model.model, state, next, room, stops, more)
                .await?;
            let probs: Vec<f32> = drafted.iter().map(|&(_, p)| p).collect();
            let width = if adaptive {
                // A rejection runs the network again over the accepted
                // tokens, unless the pass kept what the rewind needs.
                let recurrent = model.model.has_recurrent_state() && !model.model.replays_windows();
                model
                    .costs
                    .borrow()
                    .mtp_window(&probs, calibration, recurrent)
            } else {
                probs.len()
            };
            let mut all = 1.0;
            spec.mtp_expected = Some(
                probs[..width]
                    .iter()
                    .map(|&p| {
                        all *= f64::from(p);
                        all
                    })
                    .sum(),
            );
            return Ok(drafted[..width].iter().map(|&(t, _)| t).collect());
        }
        Ok(Vec::new())
    }

    /// Runs the pending `token` and `drafts` in one forward pass and picks
    /// the token of each position until one differs from the draft (see
    /// [`crate::speculative`]). Returns the first token and queues the
    /// others; `None` (nothing run) when the state cannot be checkpointed,
    /// which turns speculation off.
    async fn speculate(
        &mut self,
        model: &LanguageModel<B>,
        token: u32,
        drafts: Vec<u32>,
    ) -> Result<Option<Picked>> {
        let started = now_ms();
        let state = &mut self.session.state;
        let base = state.len();
        let Ok(mut checkpoint) = model.model.window_checkpoint(state) else {
            self.spec = None;
            return Ok(None);
        };
        let k = drafts.len();
        let mut inputs = Vec::with_capacity(k + 1);
        inputs.push(token);
        inputs.extend_from_slice(&drafts);
        let mtp = self.spec.as_ref().is_some_and(|s| s.mtp.is_some());
        let options = ForwardOptions {
            logits: Logits::All,
            hidden_states: if mtp {
                vec![model.model.layers().len()]
            } else {
                Vec::new()
            },
        };
        let out =
            model
                .model
                .forward_window(state, &inputs, base, &options, checkpoint.as_mut())?;
        let hidden = out.hidden_states.into_iter().next().map(|(_, h)| h);
        let logits = out
            .logits
            .ok_or_else(|| ModelError::State("no logits computed".to_owned()))?;
        let b = model.model.backend();
        let stops = |t: u32| {
            (!self.options.ignore_stop_tokens && model.is_stop_token(t))
                || self.options.stop_tokens.contains(&t)
        };
        // Each position is sampled exactly as a plain step would sample it.
        let mut picks: Vec<(u32, Sampler)> = Vec::with_capacity(k + 1);
        if let Some(candidates) = self.sampler.candidates_needed() {
            let rows = b.top_k(&logits, candidates).await.map_err(backend)?;
            for (i, row) in rows.iter().enumerate().take(k + 1) {
                let t = self.sampler.sample_candidates(row);
                picks.push((t, self.sampler.clone()));
                if i == k || drafts[i] != t || stops(t) {
                    break;
                }
            }
        } else {
            let values = b.read(&logits).await.map_err(backend)?;
            let vocab = values.len() / (k + 1);
            let mut generated = self.generated.clone();
            for (i, row) in values.chunks_exact(vocab.max(1)).enumerate().take(k + 1) {
                let mut row = row.to_vec();
                let context = &self.session.state.tokens()[..base + i + 1];
                let t = self
                    .sampler
                    .sample_with_history(&mut row, context, &generated);
                picks.push((t, self.sampler.clone()));
                if i == k || drafts[i] != t || stops(t) {
                    break;
                }
                generated.push(t);
            }
        }
        if picks.is_empty() {
            return Err(ModelError::State(
                "no logits for a speculative pass".to_owned(),
            ));
        }
        let accepted = picks.len() - 1;
        model.model.rewind_window(
            &mut self.session.state,
            checkpoint.as_ref(),
            base + accepted + 1,
        )?;
        if let Some(hidden) = hidden {
            let kept = if accepted < k {
                b.slice_rows(&hidden, 0, accepted + 1).map_err(backend)?
            } else {
                hidden
            };
            self.push_hidden(model, base, Some(&kept))?;
        }
        self.stats.speculative_passes += 1;
        self.stats.drafted_tokens += k;
        self.stats.accepted_tokens += accepted;
        let timing = self.timing();
        let Some(spec) = self.spec.as_mut() else {
            return Ok(None);
        };
        match spec.mtp_expected.take() {
            Some(expected) => spec.controller.record_mtp(expected, accepted),
            None => spec.controller.record(k, accepted),
        }
        if timing && let (Some(started), Some(now)) = (started, now_ms()) {
            model.costs.borrow_mut().record(k + 1, now - started);
        }
        let mut picks = picks.into_iter().map(|(token, sampler)| {
            (
                Picked {
                    token,
                    logprob: None,
                    top_logprobs: Vec::new(),
                    forced: false,
                },
                sampler,
            )
        });
        let Some((first, sampler)) = picks.next() else {
            return Ok(None);
        };
        spec.rewind_sampler = Some(sampler);
        spec.queue = picks.collect();
        spec.checkpoint = if spec.queue.is_empty() {
            None
        } else {
            checkpoint
        };
        Ok(Some(first))
    }

    /// Drops the tokens a speculative pass confirmed but that were not
    /// returned, and rewinds the state and the sampler to where a plain
    /// generation would be.
    fn drop_queue(&mut self) -> Result<()> {
        let Some(spec) = self.spec.as_mut() else {
            return Ok(());
        };
        spec.stale = false;
        let ahead = spec.queue.len();
        spec.queue.clear();
        let checkpoint = spec.checkpoint.take();
        let sampler = spec.rewind_sampler.take();
        if ahead == 0 {
            return Ok(());
        }
        if let Some(sampler) = sampler {
            self.sampler = sampler;
        }
        let len = self.session.state.len().saturating_sub(ahead);
        let model = Rc::clone(&self.session.model);
        model
            .model
            .rewind_window(&mut self.session.state, checkpoint.as_ref(), len)?;
        if let Some(mtp) = self.spec.as_mut().and_then(|s| s.mtp.as_mut()) {
            mtp.rewind(model.model.backend(), len)?;
        }
        Ok(())
    }

    /// Marks the tokens confirmed ahead for dropping at the next step.
    fn invalidate_queue(&mut self) {
        if let Some(spec) = &mut self.spec
            && !spec.queue.is_empty()
        {
            spec.stale = true;
        }
    }

    /// Whether the JSON constraint applies to the next token (not inside a
    /// reasoning block).
    fn json_active(&self) -> bool {
        self.json.is_some() && !self.thinking.as_ref().is_some_and(ThinkingTracker::inside)
    }

    /// Picks the next token from the logits of the last position: a forced
    /// token, or a sample after the logits processors, the JSON constraint
    /// and the sampler.
    async fn pick(&mut self, model: &LanguageModel<B>, logits: &B::Tensor) -> Result<Picked> {
        let forced = self.forced.pop_front();
        if let Some(token) = forced
            && self.options.logprobs.is_none()
        {
            return Ok(Picked {
                token,
                logprob: None,
                top_logprobs: Vec::new(),
                forced: true,
            });
        }
        let b = model.model.backend();
        // Without controls that need every logit, greedy and top-k sampling
        // only need the best few, which the backend selects itself (a GPU
        // then returns a few ids instead of the whole vocabulary).
        let full =
            self.options.logprobs.is_some() || !self.processors.is_empty() || self.json_active();
        if forced.is_none()
            && !full
            && let Some(k) = self.sampler.candidates_needed()
        {
            let top = b.top_k(logits, k).await.map_err(backend)?;
            let token = self
                .sampler
                .sample_candidates(top.first().map_or(&[], Vec::as_slice));
            return Ok(Picked {
                token,
                logprob: None,
                top_logprobs: Vec::new(),
                forced: false,
            });
        }
        let mut logits = b.read(logits).await.map_err(backend)?;
        // Log-probabilities of the model's own distribution.
        let raw = self.options.logprobs.map(|n| {
            let top = top_logprobs(&logits, n);
            (logsumexp(&logits), top, logits.clone())
        });
        let token = match forced {
            Some(token) => token,
            None => {
                for processor in &mut self.processors {
                    processor.process(&mut logits, &self.generated)?;
                }
                if self.json_active() {
                    self.mask_json(model, &mut logits);
                }
                self.sampler.sample_with_history(
                    &mut logits,
                    self.session.state.tokens(),
                    &self.generated,
                )
            }
        };
        let (logprob, top_logprobs) = match raw {
            Some((lse, top, raw)) => (
                Some(
                    raw.get(token as usize)
                        .map_or(f32::NEG_INFINITY, |&v| v - lse),
                ),
                top,
            ),
            None => (None, Vec::new()),
        };
        Ok(Picked {
            token,
            logprob,
            top_logprobs,
            forced: forced.is_some(),
        })
    }

    /// Forbids the tokens that cannot continue the JSON document; stop
    /// tokens are allowed once the document is complete.
    fn mask_json(&mut self, model: &LanguageModel<B>, logits: &mut [f32]) {
        let Some(matcher) = &self.json else {
            return;
        };
        let table = model.token_table();
        self.allowed.resize(table.len(), false);
        matcher.allowed_tokens(table, &mut self.allowed);
        let accepting = matcher.is_accepting();
        // The output may open with a reasoning block, left unconstrained.
        let open = self
            .think_open
            .filter(|_| self.generated.is_empty())
            .map(|id| id as usize);
        for (id, logit) in logits.iter_mut().enumerate() {
            if Some(id) == open {
                continue;
            }
            let id_u32 = id as u32;
            let stop = (!self.options.ignore_stop_tokens && model.is_stop_token(id_u32))
                || self.options.stop_tokens.contains(&id_u32);
            let ok = if stop {
                accepting
            } else {
                self.allowed.get(id).copied().unwrap_or(false)
            };
            if !ok {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Where the first stop string starts in the text not yet returned.
    fn find_stop(&self) -> Option<usize> {
        let pending = &self.text[self.emitted..];
        self.options
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| pending.find(s.as_str()))
            .min()
    }

    /// Returns the text that is safe to emit: up to a stop string (which
    /// ends generation) or up to a suffix that could still become one.
    fn take_text(&mut self) -> String {
        // Text before `emitted` cannot start a stop string: possible starts
        // are always held back.
        let end = if let Some(at) = self.find_stop() {
            self.finish = Some(FinishReason::StopString);
            self.emitted + at
        } else {
            // Hold back the longest suffix that is a prefix of a stop string.
            let pending = &self.text[self.emitted..];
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

    /// Drains the decoder and everything held back (still cut at a stop
    /// string the decoder's tail completes).
    fn flush(&mut self) -> Result<String> {
        let tail = self.decoder.flush(&self.session.model.tokenizer)?;
        self.text.push_str(&tail);
        if self.finish == Some(FinishReason::StopString) {
            return Ok(String::new());
        }
        let end = match self.find_stop() {
            Some(at) => {
                self.finish = Some(FinishReason::StopString);
                self.emitted + at
            }
            None => self.text.len(),
        };
        let out = self.text[self.emitted..end].to_owned();
        self.emitted = self.text.len();
        Ok(out)
    }
}

/// Encodes the images and videos of `media` whose tokens start at or after
/// `start` (the cache holds the earlier ones) and registers their
/// embeddings with the state.
fn register_media<B: Backend>(
    model: &LanguageModel<B>,
    state: &mut State<B>,
    media: &MediaPrompt,
    start: usize,
) -> Result<()> {
    let Some(vision) = &model.vision else {
        return Ok(());
    };
    let b = model.model.backend();
    let mut encoded: Vec<Option<Vec<B::Tensor>>> = media.media.iter().map(|_| None).collect();
    for span in media.spans.iter().filter(|s| s.start >= start) {
        if encoded[span.media].is_none() {
            encoded[span.media] = Some(vision.encode(b, &media.media[span.media])?);
        }
        let embeddings = encoded[span.media]
            .as_ref()
            .and_then(|runs| runs.get(span.run))
            .cloned()
            .ok_or_else(|| ModelError::State("missing image embeddings".to_owned()))?;
        model.model.add_media(
            state,
            MediaSpan {
                start: span.start,
                len: span.len,
                key: span.key,
                embeddings,
                positions: span.positions.clone(),
                delta: span.delta,
            },
        )?;
    }
    Ok(())
}

/// Rewinds `state` to the longest prefix it shares with `prompt` (keeping at
/// least one prompt token to run) and returns that length. Models that cannot
/// rewind are reset instead.
///
/// `spans` lists the `(start, len, key)` of the prompt's image and video
/// tokens: the same tokens with other pixels differ, so the reused prefix
/// stops at the first image that is not the cached one, and never ends
/// inside an image.
fn reuse_prefix<B: Backend>(
    model: &TextModel<B>,
    state: &mut State<B>,
    prompt: &[u32],
    spans: &[(usize, usize, u64)],
) -> usize {
    let mut common = state
        .tokens()
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count();
    let cached: Vec<(usize, usize, u64)> = state
        .media()
        .iter()
        .map(|m| (m.start, m.len, m.key))
        .collect();
    for (start, _, _) in cached
        .iter()
        .filter(|c| !spans.contains(c))
        .chain(spans.iter().filter(|s| !cached.contains(s)))
    {
        common = common.min(*start);
    }
    let mut keep = common.min(prompt.len() - 1);
    if let Some(&(start, _, _)) = spans
        .iter()
        .find(|(start, len, _)| *start < keep && keep < start + len)
    {
        keep = start;
    }
    // Media registered ahead of a generation that never ran are dropped.
    let len = state.len();
    state.forget_media_from(len);
    if keep == state.len() || model.truncate_state(state, keep) {
        keep
    } else {
        model.reset_state(state);
        0
    }
}
