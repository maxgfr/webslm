//! Loaded models and sessions exposed to JavaScript.
//!
//! One wasm instance can hold any number of [`WasmModel`]s, and each model
//! any number of [`WasmSession`]s (independent KV caches over shared
//! weights). Calls that run the network return promises; a session runs one
//! call at a time and rejects concurrent calls with code `"BUSY"`.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use js_sys::{Float32Array, Function, Object, Promise, Reflect};
use serde::Serialize;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;
use webslm_cpu::CpuBackend;
use webslm_models::{FinishReason, ForwardOutput, LanguageModel, Logits, Session};
use webslm_ops::Backend;

use crate::error::BindingError;
use crate::options::{
    ForwardOptionsJs, GenerateOptionsJs, LoadOptionsJs, parse_kwargs, parse_messages,
};
use crate::source::{JsSource, await_value};

type Lm = LanguageModel<CpuBackend>;

/// A loaded checkpoint, with a default session used by `chat` and
/// `generate`.
#[wasm_bindgen]
pub struct WasmModel {
    model: Rc<Lm>,
    default_session: WasmSession,
}

#[wasm_bindgen]
impl WasmModel {
    /// Loads a checkpoint from `source`. `options_json` is a JSON object:
    /// `{ format?: "q8" | "q4" | "f32" | "f16" | "bf16", contextLength?: number,
    /// deterministic?: boolean }`.
    pub async fn load(source: JsSource, options_json: String) -> Result<WasmModel, JsValue> {
        let options = LoadOptionsJs::parse(&options_json)?.to_load_options()?;
        let model = LanguageModel::load(source, CpuBackend, &options)
            .await
            .map_err(BindingError::from)?;
        let model = Rc::new(model);
        let default_session = WasmSession::new(Rc::clone(&model))?;
        Ok(WasmModel {
            model,
            default_session,
        })
    }

    /// Describes the model; see [`ModelInfo`].
    pub fn info(&self) -> Result<JsValue, JsValue> {
        let info = ModelInfo::new(&self.model);
        Ok(info.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
    }

    /// Starts a new, empty session over the same weights.
    #[wasm_bindgen(js_name = createSession)]
    pub fn create_session(&self) -> Result<WasmSession, JsValue> {
        Ok(WasmSession::new(Rc::clone(&self.model))?)
    }

    /// Answers a conversation in the default session; see
    /// [`WasmSession::chat`].
    pub fn chat(&self, messages_json: String, options_json: String, on_delta: Function) -> Promise {
        self.default_session
            .chat(messages_json, options_json, on_delta)
    }

    /// Completes raw text in the default session; see
    /// [`WasmSession::generate`].
    pub fn generate(&self, prompt: String, options_json: String, on_delta: Function) -> Promise {
        self.default_session
            .generate(prompt, options_json, on_delta)
    }

    /// Clears the default session.
    pub fn reset(&self) -> Result<(), JsValue> {
        self.default_session.reset()
    }

    /// Encodes text into token ids.
    pub fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, JsValue> {
        Ok(self
            .model
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(BindingError::from)?)
    }

    /// Decodes token ids into text.
    pub fn detokenize(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, JsValue> {
        Ok(self
            .model
            .tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(BindingError::from)?)
    }

    /// Renders a conversation (JSON array of `{ role, content }`) with the
    /// chat template, ending with the header of a new assistant turn.
    /// `kwargs_json` holds extra template variables, e.g.
    /// `{"enable_thinking": false}`.
    #[wasm_bindgen(js_name = renderChat)]
    pub fn render_chat(&self, messages_json: &str, kwargs_json: &str) -> Result<String, JsValue> {
        let messages = parse_messages(messages_json)?;
        let kwargs = parse_kwargs(kwargs_json)?;
        Ok(self
            .model
            .render_chat(&messages, &kwargs)
            .map_err(BindingError::from)?)
    }
}

/// Summary returned by `WasmModel.info()`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub model_type: String,
    pub architecture: String,
    pub backend: &'static str,
    /// CPU kernel set, e.g. `"relaxed-simd"`.
    pub kernels: &'static str,
    /// Whether the deterministic kernels run.
    pub deterministic: bool,
    /// Threads the kernels split work across.
    pub threads: usize,
    pub weight_format: &'static str,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub ties_embeddings: bool,
    pub has_recurrent_state: bool,
    pub has_chat_template: bool,
    pub stop_tokens: Vec<u32>,
    pub tokenizer: TokenizerInfo,
    pub generation_config: GenerationConfigInfo,
    pub files: Vec<FileInfo>,
}

/// Sampling defaults of `generation_config.json` (fields it does not set are
/// left out).
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerationConfigInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
}

/// Tokenizer part of [`ModelInfo`].
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenizerInfo {
    pub vocab_size: usize,
    pub stop_token_strings: Vec<String>,
}

/// One file read while loading.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileInfo {
    pub file: String,
    /// Hex SHA-256 when the file was read whole.
    pub sha256: Option<String>,
    pub bytes_read: u64,
    pub reads: u64,
}

impl ModelInfo {
    pub fn new(model: &Lm) -> Self {
        let net = &model.model;
        Self {
            model_type: model.config.model_type.clone(),
            architecture: format!("{:?}", net.architecture()).to_lowercase(),
            backend: net.backend().name(),
            kernels: net.backend().isa().name(),
            deterministic: net.backend().is_deterministic(),
            threads: webslm_cpu::num_threads(),
            weight_format: net.weight_format().as_str(),
            hidden_size: net.hidden_size(),
            num_layers: net.layers().len(),
            vocab_size: net.vocab_size(),
            context_length: net.context_length(),
            ties_embeddings: net.ties_embeddings(),
            has_recurrent_state: net.has_recurrent_state(),
            has_chat_template: model.chat_template.is_some(),
            stop_tokens: model.stop_tokens.clone(),
            tokenizer: TokenizerInfo {
                vocab_size: model.tokenizer.vocab_size(),
                stop_token_strings: model
                    .stop_tokens
                    .iter()
                    .filter_map(|&id| model.tokenizer.id_to_token(id))
                    .collect(),
            },
            generation_config: GenerationConfigInfo {
                do_sample: model.generation_config.do_sample,
                temperature: model.generation_config.temperature,
                top_k: model.generation_config.top_k,
                top_p: model.generation_config.top_p,
                min_p: model.generation_config.min_p,
                repetition_penalty: model.generation_config.repetition_penalty,
            },
            files: model
                .files
                .iter()
                .map(|f| FileInfo {
                    file: f.file.clone(),
                    sha256: f.sha256.clone(),
                    bytes_read: f.bytes_read,
                    reads: f.reads,
                })
                .collect(),
        }
    }
}

/// An independent conversation (KV cache) over a model.
#[wasm_bindgen]
pub struct WasmSession {
    model: Rc<Lm>,
    /// `None` while a call runs: the session is moved into the future.
    session: Rc<RefCell<Option<Session<CpuBackend>>>>,
    /// Positions in the cache, kept readable while a call runs.
    length: Rc<Cell<usize>>,
}

/// Puts a session back into its slot when a call ends, even on error.
struct Lease {
    slot: Rc<RefCell<Option<Session<CpuBackend>>>>,
    length: Rc<Cell<usize>>,
    session: Option<Session<CpuBackend>>,
}

impl Lease {
    fn take(
        slot: &Rc<RefCell<Option<Session<CpuBackend>>>>,
        length: &Rc<Cell<usize>>,
    ) -> Result<Self, BindingError> {
        let session = slot.borrow_mut().take().ok_or_else(BindingError::busy)?;
        Ok(Self {
            slot: Rc::clone(slot),
            length: Rc::clone(length),
            session: Some(session),
        })
    }

    /// The leased session (always present until the lease is dropped).
    fn get(&mut self) -> Result<&mut Session<CpuBackend>, BindingError> {
        self.session.as_mut().ok_or_else(BindingError::busy)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            self.length.set(session.len());
            *self.slot.borrow_mut() = Some(session);
        }
    }
}

impl WasmSession {
    fn new(model: Rc<Lm>) -> Result<Self, BindingError> {
        let session = Session::new(Rc::clone(&model))?;
        Ok(Self {
            model,
            session: Rc::new(RefCell::new(Some(session))),
            length: Rc::new(Cell::new(0)),
        })
    }

    fn lease(&self) -> Result<Lease, BindingError> {
        Lease::take(&self.session, &self.length)
    }

    fn run_generation(
        &self,
        input: GenerationInput,
        options_json: String,
        on_delta: Function,
    ) -> Promise {
        let lease = self.lease();
        let model = Rc::clone(&self.model);
        future_to_promise(async move {
            let mut lease = lease?;
            let options = GenerateOptionsJs::parse(&options_json)?;
            let mut generate = options.to_generate_options(&model.generation_config)?;
            if generate.sampling.seed.is_none() && !generate.sampling.is_greedy() {
                generate.sampling.seed = Some(random_seed());
            }
            let session = lease.get()?;
            let mut generation = match input {
                GenerationInput::Chat(messages_json) => {
                    let messages = parse_messages(&messages_json)?;
                    session.chat(&messages, generate)
                }
                GenerationInput::Text(prompt) => session.complete(
                    &prompt,
                    options.add_special_tokens.unwrap_or(true),
                    generate,
                ),
            }
            .map_err(BindingError::from)?;

            let mut text = String::new();
            let mut tokens = Vec::new();
            let mut stopped = false;
            while let Some(step) = generation.next().await.map_err(BindingError::from)? {
                tokens.push(step.token);
                text.push_str(&step.text);
                let verdict = on_delta.call2(
                    &JsValue::NULL,
                    &JsValue::from_str(&step.text),
                    &JsValue::from_f64(f64::from(step.token)),
                )?;
                let verdict = await_value(verdict).await?;
                if verdict == JsValue::FALSE && step.finish.is_none() {
                    stopped = true;
                    break;
                }
            }
            let stats = generation.stats();
            let finish = if stopped {
                "aborted"
            } else {
                match generation.finish_reason() {
                    Some(FinishReason::StopToken) => "stop",
                    Some(FinishReason::StopString) => "stop_string",
                    Some(FinishReason::ContextFull) => "context_full",
                    Some(FinishReason::MaxTokens) | None => "length",
                }
            };
            drop(generation);
            let summary = GenerationSummary {
                text,
                tokens,
                finish_reason: finish,
                prompt_tokens: stats.prompt_tokens,
                reused_tokens: stats.reused_tokens,
                generated_tokens: stats.generated_tokens,
                length: lease.get()?.len(),
            };
            Ok(summary.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
        })
    }

    fn run_forward(&self, ids: Vec<u32>, options_json: String, default: Logits) -> Promise {
        let lease = self.lease();
        let model = Rc::clone(&self.model);
        future_to_promise(async move {
            let mut lease = lease?;
            let options = ForwardOptionsJs::parse(&options_json)?
                .to_forward_options(default, model.model.layers().len())?;
            if ids.is_empty() {
                return Err(BindingError::invalid_argument("ids must not be empty").into());
            }
            let session = lease.get()?;
            if session.len() + ids.len() > session.state().capacity() {
                return Err(BindingError::new(
                    crate::error::INVALID_STATE,
                    format!(
                        "{} positions do not fit: the session holds {} of {}",
                        ids.len(),
                        session.len(),
                        session.state().capacity()
                    ),
                )
                .into());
            }
            let output = session
                .score(&ids, &options)
                .await
                .map_err(BindingError::from)?;
            forward_output_to_js(
                output,
                ids.len(),
                model.model.vocab_size(),
                model.model.hidden_size(),
                session.len(),
            )
        })
    }
}

enum GenerationInput {
    Chat(String),
    Text(String),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerationSummary {
    text: String,
    tokens: Vec<u32>,
    finish_reason: &'static str,
    prompt_tokens: usize,
    reused_tokens: usize,
    generated_tokens: usize,
    length: usize,
}

#[wasm_bindgen]
impl WasmSession {
    /// Answers a conversation: `messages_json` is a JSON array of
    /// `{ role, content }`, `options_json` a JSON object of generation
    /// options (`maxTokens`, `temperature`, `topK`, `topP`, `minP`,
    /// `repetitionPenalty`, `seed`, `stop`, `templateKwargs`,
    /// `ignoreStopTokens`). Turns already in the cache are not recomputed.
    ///
    /// `on_delta(text, tokenId)` runs after every token; returning `false`
    /// (or a promise resolving to `false`) stops the generation. Resolves to
    /// `{ text, tokens, finishReason, promptTokens, reusedTokens,
    /// generatedTokens, length }`; `finishReason` is `"stop"`,
    /// `"stop_string"`, `"length"`, `"context_full"` or `"aborted"`.
    pub fn chat(&self, messages_json: String, options_json: String, on_delta: Function) -> Promise {
        self.run_generation(GenerationInput::Chat(messages_json), options_json, on_delta)
    }

    /// Completes raw text, without the chat template (`addSpecialTokens`
    /// in the options, default `true`, adds the tokenizer's BOS). Same
    /// callback and result as [`WasmSession::chat`].
    pub fn generate(&self, prompt: String, options_json: String, on_delta: Function) -> Promise {
        self.run_generation(GenerationInput::Text(prompt), options_json, on_delta)
    }

    /// Teacher-forced pass: appends `ids` to the cache. `options_json`:
    /// `{ logits?: "all" | "last" | "none", hiddenStates?: number[] }`
    /// (default `"last"`). Hidden state `i` is the residual stream after
    /// layer `i` counted from 1, `0` the embedding output, all before the
    /// final norm (the `output_hidden_states` indexing of `transformers`).
    ///
    /// Resolves to `{ logits?: Float32Array, hidden: { [i]: Float32Array },
    /// positions, vocabSize, hiddenSize, length }`; arrays are row-major,
    /// one row per position.
    pub fn score(&self, ids: Vec<u32>, options_json: String) -> Promise {
        self.run_forward(ids, options_json, Logits::Last)
    }

    /// One decode step with a token chosen by the caller. `options_json`:
    /// `{ logits?: boolean, hiddenStates?: number[] }` (logits by default).
    pub fn step(&self, id: u32, options_json: String) -> Promise {
        self.run_forward(vec![id], options_json, Logits::Last)
    }

    /// Number of positions in the cache.
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.length.get()
    }

    /// Largest number of positions the cache holds.
    #[wasm_bindgen(getter)]
    pub fn capacity(&self) -> Result<usize, JsValue> {
        let slot = self.session.borrow();
        let session = slot.as_ref().ok_or_else(BindingError::busy)?;
        Ok(session.state().capacity())
    }

    /// The token ids in the cache.
    pub fn tokens(&self) -> Result<Vec<u32>, JsValue> {
        let slot = self.session.borrow();
        let session = slot.as_ref().ok_or_else(BindingError::busy)?;
        Ok(session.state().tokens().to_vec())
    }

    /// Keeps the first `len` positions. Models with recurrent layers (LFM2)
    /// can only be reset.
    pub fn truncate(&self, len: usize) -> Result<(), JsValue> {
        let mut lease = self.lease()?;
        lease.get()?.truncate(len).map_err(BindingError::from)?;
        Ok(())
    }

    /// Empties the cache.
    pub fn reset(&self) -> Result<(), JsValue> {
        let mut lease = self.lease()?;
        lease.get()?.reset();
        Ok(())
    }
}

fn forward_output_to_js(
    output: ForwardOutput,
    positions: usize,
    vocab_size: usize,
    hidden_size: usize,
    length: usize,
) -> Result<JsValue, JsValue> {
    let result = Object::new();
    let set = |key: &str, value: &JsValue| Reflect::set(&result, &JsValue::from_str(key), value);
    if let Some(logits) = output.logits {
        set("logits", &Float32Array::from(logits.as_slice()).into())?;
    }
    let hidden = Object::new();
    for (index, values) in output.hidden_states {
        Reflect::set(
            &hidden,
            &JsValue::from_f64(index as f64),
            &Float32Array::from(values.as_slice()).into(),
        )?;
    }
    set("hidden", &hidden.into())?;
    set("positions", &JsValue::from_f64(positions as f64))?;
    set("vocabSize", &JsValue::from_f64(vocab_size as f64))?;
    set("hiddenSize", &JsValue::from_f64(hidden_size as f64))?;
    set("length", &JsValue::from_f64(length as f64))?;
    Ok(result.into())
}

/// A sampling seed from `Math.random` (the standard library has no entropy
/// source on `wasm32-unknown-unknown`).
fn random_seed() -> u64 {
    let high = (js_sys::Math::random() * f64::from(u32::MAX)) as u64;
    let low = (js_sys::Math::random() * f64::from(u32::MAX)) as u64;
    (high << 32) | low
}
