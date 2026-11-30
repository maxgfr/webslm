//! `webslm serve`: an OpenAI-compatible HTTP API.
//!
//! Routes: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` and
//! `POST /v1/completions` (both with `stream: true` server-sent events).
//!
//! # Concurrency
//!
//! The engine types are `Rc`-based and not `Send`, so every model lives on
//! its own thread, with a single-threaded Tokio runtime and a `LocalSet`.
//! HTTP handlers (on a multi-threaded runtime) send it jobs over a channel.
//! Jobs are taken in FIFO order; up to `--max-concurrent` generations run at
//! once, interleaved token by token (each yields after every token), and
//! later requests wait their turn. Each running generation uses one of a
//! pool of sessions, picked by the longest prompt prefix already in its KV
//! cache, so a multi-turn conversation only prefills its new turn. The
//! kernels of every model share one CPU thread pool.
//!
//! A client that disconnects (or drops a stream) cancels its generation
//! before the next token, and a request still waiting is skipped.
//!
//! A model can be served with a PEFT LoRA adapter merged into its weights
//! at load (`--adapter`); `/v1/models` reports it.

use std::cell::RefCell;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::{Semaphore, mpsc, oneshot};
use webslm_core::{ChatMessage, SamplingParams, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{FinishReason, GenerateOptions, LanguageModel, Session};

use crate::args::ServeArgs;
use crate::model::{AdapterSpec, default_sampling, load, locate, locate_adapter};
use crate::{CliError, CliResult};

/// Server settings.
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// Address to bind (port 0 picks a free one).
    pub addr: SocketAddr,
    /// Bearer key required on `/v1` routes.
    pub api_key: Option<String>,
    /// Weight format of every model.
    pub weight_format: WeightFormat,
    /// Generations interleaved per model.
    pub max_concurrent: usize,
    /// Context length of every session (`None`: model default).
    pub context_length: Option<usize>,
    /// Answer CORS preflights and allow any origin.
    pub cors: bool,
}

/// A model to serve.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    /// API model id.
    pub id: String,
    /// Checkpoint directory.
    pub dir: PathBuf,
    /// LoRA adapter merged into the weights at load.
    pub adapter: Option<AdapterSpec>,
}

/// A running server; dropping it does not stop it, call
/// [`RunningServer::shutdown`].
pub struct RunningServer {
    /// The bound address.
    pub addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl RunningServer {
    /// Stops accepting connections, lets in-flight requests finish and
    /// waits for the server task.
    pub async fn shutdown(mut self) -> CliResult {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        self.task.await??;
        Ok(())
    }

    /// Waits until the server stops (after a signal-triggered shutdown).
    pub async fn wait(self) -> CliResult {
        self.task.await??;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Model workers
// ---------------------------------------------------------------------------

/// What to generate from.
#[derive(Debug, Clone)]
enum Prompt {
    Chat(Vec<ChatMessage>),
    Text(String),
}

/// A generation request sent to a model thread.
struct Job {
    prompt: Prompt,
    options: GenerateOptions,
    /// `max_tokens` from the request; `None` fills the context.
    max_tokens: Option<usize>,
    events: mpsc::UnboundedSender<Event>,
}

/// Progress of a job, sent back to the HTTP handler.
#[derive(Debug)]
enum Event {
    Text(String),
    Done {
        finish: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error(ApiError),
}

/// The handle HTTP handlers use to reach a model thread.
struct ModelHandle {
    id: String,
    created: u64,
    context_length: usize,
    /// Sampling defaults from the checkpoint's `generation_config.json`.
    defaults: SamplingParams,
    /// The merged adapter, as listed by `/v1/models`.
    adapter: Option<Value>,
    jobs: mpsc::UnboundedSender<Job>,
}

/// Loads `spec` on a new thread and serves its jobs there. Returns once the
/// model is loaded.
fn spawn_model(spec: ModelSpec, options: &ServerOptions) -> CliResult<ModelHandle> {
    type Ready = Result<(usize, SamplingParams, Option<Value>), String>;
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Ready>();
    let (jobs_tx, jobs_rx) = mpsc::unbounded_channel::<Job>();
    let format = options.weight_format;
    let context = options.context_length;
    let max_concurrent = options.max_concurrent.max(1);
    let dir = spec.dir.clone();
    let adapter = spec.adapter.clone();
    std::thread::Builder::new()
        .name(format!("model {}", spec.id))
        .spawn(move || {
            let lm = match load(&dir, format, context, adapter.as_ref()) {
                Ok(lm) => lm,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            let defaults = default_sampling(&lm.generation_config);
            let merged = adapter.as_ref().zip(lm.adapter()).map(|(spec, report)| {
                json!({
                    "id": spec.id,
                    "scale": report.scale,
                    "rank": report.rank,
                    "modules": report.modules.len(),
                })
            });
            let _ = ready_tx.send(Ok((lm.model.context_length(), defaults, merged)));
            let local = tokio::task::LocalSet::new();
            local.block_on(&runtime, model_loop(Rc::new(lm), jobs_rx, max_concurrent));
        })?;
    let (context_length, defaults, adapter) = ready_rx
        .recv()
        .map_err(|_| format!("the thread loading {} stopped", spec.id))?
        .map_err(|e| format!("cannot load {}: {e}", spec.id))?;
    Ok(ModelHandle {
        id: spec.id,
        created: unix_now(),
        context_length,
        defaults,
        adapter,
        jobs: jobs_tx,
    })
}

/// Sessions not currently generating, reused for their KV caches.
type SessionPool = Rc<RefCell<Vec<Session<CpuBackend>>>>;

/// Takes jobs in order, running up to `max_concurrent` at once.
async fn model_loop(
    lm: Rc<LanguageModel<CpuBackend>>,
    mut jobs: mpsc::UnboundedReceiver<Job>,
    max_concurrent: usize,
) {
    let slots = Arc::new(Semaphore::new(max_concurrent));
    let pool: SessionPool = Rc::new(RefCell::new(Vec::new()));
    while let Some(job) = jobs.recv().await {
        // Waiting here keeps the queue FIFO.
        let Ok(permit) = Arc::clone(&slots).acquire_owned().await else {
            break;
        };
        let lm = Rc::clone(&lm);
        let pool = Rc::clone(&pool);
        tokio::task::spawn_local(async move {
            run_job(&lm, &pool, job).await;
            drop(permit);
        });
    }
    // Let running generations finish before the runtime goes away.
    let _ = slots.acquire_many(max_concurrent as u32).await;
}

/// Picks the pooled session sharing the longest prefix with `ids` (or a new
/// one).
fn take_session(
    lm: &Rc<LanguageModel<CpuBackend>>,
    pool: &SessionPool,
    ids: &[u32],
) -> Result<Session<CpuBackend>, ApiError> {
    let mut pool = pool.borrow_mut();
    let best = pool
        .iter()
        .enumerate()
        .max_by_key(|(_, s)| {
            s.state()
                .tokens()
                .iter()
                .zip(ids)
                .take_while(|(a, b)| a == b)
                .count()
        })
        .map(|(i, _)| i);
    match best {
        Some(i) => Ok(pool.swap_remove(i)),
        None => Session::new(Rc::clone(lm)).map_err(ApiError::internal),
    }
}

/// Tokenizes the prompt the way `Session::chat` / `Session::complete` do.
fn prompt_ids(lm: &LanguageModel<CpuBackend>, job: &Job) -> Result<Vec<u32>, ApiError> {
    let ids = match &job.prompt {
        Prompt::Chat(messages) => {
            let text = lm
                .render_chat(messages, &job.options.template_kwargs)
                .map_err(|e| ApiError::bad_request(e.to_string(), Some("messages")))?;
            lm.tokenizer.encode(&text, false)
        }
        Prompt::Text(text) => lm.tokenizer.encode(text, true),
    }
    .map_err(ApiError::internal)?;
    if ids.is_empty() {
        return Err(ApiError::bad_request("the prompt is empty", None));
    }
    Ok(ids)
}

async fn run_job(lm: &Rc<LanguageModel<CpuBackend>>, pool: &SessionPool, mut job: Job) {
    if job.events.is_closed() {
        return; // The client left while the request was queued.
    }
    let ids = match prompt_ids(lm, &job) {
        Ok(ids) => ids,
        Err(e) => {
            let _ = job.events.send(Event::Error(e));
            return;
        }
    };
    let capacity = lm.model.context_length();
    if ids.len() >= capacity {
        let _ = job.events.send(Event::Error(ApiError::bad_request(
            format!(
                "the prompt has {} tokens; this model's context holds {capacity} (see --ctx)",
                ids.len()
            ),
            Some("messages"),
        )));
        return;
    }
    job.options.max_new_tokens = job.max_tokens.unwrap_or(capacity - ids.len());
    let mut session = match take_session(lm, pool, &ids) {
        Ok(s) => s,
        Err(e) => {
            let _ = job.events.send(Event::Error(e));
            return;
        }
    };
    let result = generate(&mut session, ids, job.options, &job.events).await;
    match result {
        Ok(()) => pool.borrow_mut().push(session),
        Err(e) => {
            // The state may be half-updated: drop the session.
            let _ = job.events.send(Event::Error(e));
        }
    }
}

async fn generate(
    session: &mut Session<CpuBackend>,
    ids: Vec<u32>,
    options: GenerateOptions,
    events: &mpsc::UnboundedSender<Event>,
) -> Result<(), ApiError> {
    let mut generation = session.tokens(ids, options).map_err(ApiError::internal)?;
    loop {
        if events.is_closed() {
            return Ok(()); // Cancelled by the client.
        }
        let step = generation.next().await.map_err(ApiError::internal)?;
        let Some(step) = step else { break };
        if !step.text.is_empty() && events.send(Event::Text(step.text)).is_err() {
            return Ok(());
        }
        if step.finish.is_some() {
            break;
        }
        // Give the other running generations their turn.
        tokio::task::yield_now().await;
    }
    let stats = generation.stats();
    let _ = events.send(Event::Done {
        finish: generation
            .finish_reason()
            .unwrap_or(FinishReason::MaxTokens),
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.generated_tokens,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// An error in the OpenAI shape:
/// `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    status: StatusCode,
    message: String,
    kind: &'static str,
    param: Option<String>,
    code: Option<&'static str>,
}

impl ApiError {
    fn bad_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            kind: "invalid_request_error",
            param: param.map(str::to_owned),
            code: None,
        }
    }

    fn internal(e: impl std::fmt::Display) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: e.to_string(),
            kind: "server_error",
            param: None,
            code: None,
        }
    }

    fn model_not_found(model: &str, available: &[String]) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: format!(
                "The model `{model}` does not exist; this server has: {}",
                available.join(", ")
            ),
            kind: "invalid_request_error",
            param: Some("model".to_owned()),
            code: Some("model_not_found"),
        }
    }

    fn unauthorized() -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: "Incorrect or missing API key; send `Authorization: Bearer <key>`".to_owned(),
            kind: "invalid_request_error",
            param: None,
            code: Some("invalid_api_key"),
        }
    }

    fn body(&self) -> Value {
        json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// `stop`: one string or a list.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

/// Message `content`: a string or a list of parts.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RequestMessage {
    role: String,
    #[serde(default)]
    content: Option<Content>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Fields shared by both endpoints.
#[derive(Debug, Deserialize)]
struct Common {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    logprobs: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    messages: Vec<RequestMessage>,
    #[serde(flatten)]
    common: Common,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PromptField {
    One(String),
    Many(Vec<String>),
    Tokens(Vec<Value>),
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    prompt: PromptField,
    #[serde(flatten)]
    common: Common,
}

fn parse_json<T: for<'de> Deserialize<'de>>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body)
        .map_err(|e| ApiError::bad_request(format!("Invalid request body: {e}"), None))
}

fn chat_messages(messages: Vec<RequestMessage>) -> Result<Vec<ChatMessage>, ApiError> {
    if messages.is_empty() {
        return Err(ApiError::bad_request(
            "`messages` must not be empty",
            Some("messages"),
        ));
    }
    messages
        .into_iter()
        .map(|m| {
            let content = match m.content {
                None => String::new(),
                Some(Content::Text(text)) => text,
                Some(Content::Parts(parts)) => {
                    let mut text = String::new();
                    for part in parts {
                        if part.kind != "text" {
                            return Err(ApiError::bad_request(
                                format!("content parts of type `{}` are not supported", part.kind),
                                Some("messages"),
                            ));
                        }
                        text.push_str(part.text.as_deref().unwrap_or_default());
                    }
                    text
                }
            };
            // OpenAI's `developer` role plays the part of `system`.
            let role = if m.role == "developer" {
                "system".to_owned()
            } else {
                m.role
            };
            Ok(ChatMessage::new(role, content))
        })
        .collect()
}

impl Common {
    /// Checks the fields and builds the generation options on top of the
    /// checkpoint's defaults.
    fn options(&self, defaults: &SamplingParams) -> Result<GenerateOptions, ApiError> {
        if let Some(n) = self.n
            && n != 1
        {
            return Err(ApiError::bad_request("Only n=1 is supported", Some("n")));
        }
        if self.tools.as_ref().is_some_and(|t| !t.is_empty()) {
            return Err(ApiError::bad_request(
                "Tool calls are not supported",
                Some("tools"),
            ));
        }
        if self
            .logprobs
            .as_ref()
            .is_some_and(|l| l.as_bool() == Some(true) || l.as_u64().is_some())
        {
            return Err(ApiError::bad_request(
                "logprobs are not supported",
                Some("logprobs"),
            ));
        }
        let mut sampling = defaults.clone();
        if let Some(t) = self.temperature {
            if !(0.0..=2.0).contains(&t) {
                return Err(ApiError::bad_request(
                    "temperature must be between 0 and 2",
                    Some("temperature"),
                ));
            }
            sampling.temperature = t;
        }
        if let Some(p) = self.top_p {
            if !(0.0..=1.0).contains(&p) || p == 0.0 {
                return Err(ApiError::bad_request(
                    "top_p must be in (0, 1]",
                    Some("top_p"),
                ));
            }
            sampling.top_p = p;
        }
        if let Some(k) = self.top_k {
            sampling.top_k = k;
        }
        if let Some(p) = self.min_p {
            sampling.min_p = p;
        }
        if let Some(r) = self.repetition_penalty {
            if r <= 0.0 {
                return Err(ApiError::bad_request(
                    "repetition_penalty must be positive",
                    Some("repetition_penalty"),
                ));
            }
            sampling.repetition_penalty = r;
        }
        sampling.seed = self.seed;
        let stop = match &self.stop {
            None => Vec::new(),
            Some(StopField::One(s)) => vec![s.clone()],
            Some(StopField::Many(list)) => list.clone(),
        };
        if stop.len() > 4 {
            return Err(ApiError::bad_request(
                "At most 4 stop sequences are supported",
                Some("stop"),
            ));
        }
        Ok(GenerateOptions {
            max_new_tokens: 0, // Set by the model thread from max_tokens.
            sampling,
            stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
            template_kwargs: self.chat_template_kwargs.clone().unwrap_or_default(),
            ignore_stop_tokens: false,
        })
    }

    fn max_tokens(&self) -> Option<usize> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    fn include_usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage)
    }
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

struct AppState {
    models: Vec<ModelHandle>,
    api_key: Option<String>,
}

impl AppState {
    fn ids(&self) -> Vec<String> {
        self.models.iter().map(|m| m.id.clone()).collect()
    }

    /// The model a request names: by exact id, case-insensitively, or by the
    /// name after the organization; the only model when none is given.
    fn find(&self, requested: Option<&str>) -> Result<&ModelHandle, ApiError> {
        let Some(name) = requested.filter(|n| !n.is_empty()) else {
            return match self.models.as_slice() {
                [only] => Ok(only),
                _ => Err(ApiError::bad_request(
                    "`model` is required when several models are served",
                    Some("model"),
                )),
            };
        };
        let short = |id: &str| id.rsplit('/').next().unwrap_or(id).to_ascii_lowercase();
        self.models
            .iter()
            .find(|m| m.id == name)
            .or_else(|| self.models.iter().find(|m| m.id.eq_ignore_ascii_case(name)))
            .or_else(|| self.models.iter().find(|m| short(&m.id) == short(name)))
            .ok_or_else(|| ApiError::model_not_found(name, &self.ids()))
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A unique response id: `prefix-` and 24 hex digits.
fn response_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    hasher.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    format!(
        "{prefix}-{:016x}{:08x}",
        hasher.finish(),
        COUNTER.load(Ordering::Relaxed) as u32
    )
}

fn finish_reason(finish: FinishReason) -> &'static str {
    match finish {
        FinishReason::StopToken | FinishReason::StopString => "stop",
        FinishReason::MaxTokens | FinishReason::ContextFull => "length",
    }
}

fn usage(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    })
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let data: Vec<Value> = state
        .models
        .iter()
        .map(|m| {
            let mut entry = json!({
                "id": m.id,
                "object": "model",
                "created": m.created,
                "owned_by": "webslm",
                "context_length": m.context_length,
            });
            if let Some(adapter) = &m.adapter {
                entry["adapter"] = adapter.clone();
            }
            entry
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

/// Which endpoint a response is shaped for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Chat,
    Completion,
}

impl Kind {
    fn id_prefix(self) -> &'static str {
        match self {
            Self::Chat => "chatcmpl",
            Self::Completion => "cmpl",
        }
    }

    /// One streamed chunk carrying `text` (and the finish reason at the end).
    fn chunk(self, meta: &Meta, text: Option<&str>, finish: Option<&str>, first: bool) -> Value {
        match self {
            Self::Chat => {
                let mut delta = Map::new();
                if first {
                    delta.insert("role".to_owned(), json!("assistant"));
                }
                if let Some(text) = text {
                    delta.insert("content".to_owned(), json!(text));
                }
                json!({
                    "id": meta.id, "object": "chat.completion.chunk", "created": meta.created,
                    "model": meta.model, "system_fingerprint": meta.fingerprint,
                    "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}],
                })
            }
            Self::Completion => json!({
                "id": meta.id, "object": "text_completion", "created": meta.created,
                "model": meta.model, "system_fingerprint": meta.fingerprint,
                "choices": [{"index": 0, "text": text.unwrap_or_default(), "logprobs": null, "finish_reason": finish}],
            }),
        }
    }

    /// The whole answer of a non-streaming request.
    fn response(self, meta: &Meta, text: &str, finish: &str, usage: Value) -> Value {
        let choice = match self {
            Self::Chat => json!({
                "index": 0, "message": {"role": "assistant", "content": text},
                "logprobs": null, "finish_reason": finish,
            }),
            Self::Completion => json!({
                "index": 0, "text": text, "logprobs": null, "finish_reason": finish,
            }),
        };
        let object = match self {
            Self::Chat => "chat.completion",
            Self::Completion => "text_completion",
        };
        json!({
            "id": meta.id, "object": object, "created": meta.created, "model": meta.model,
            "system_fingerprint": meta.fingerprint, "choices": [choice], "usage": usage,
        })
    }
}

/// Identity of one response.
#[derive(Debug, Clone)]
struct Meta {
    id: String,
    created: u64,
    model: String,
    fingerprint: String,
}

/// Sends a job to the model and shapes the answer, streamed or whole.
async fn respond(
    state: &AppState,
    kind: Kind,
    common: Common,
    prompt: Prompt,
) -> Result<Response, ApiError> {
    let model = state.find(common.model.as_deref())?;
    let options = common.options(&model.defaults)?;
    let max_tokens = match (kind, common.max_tokens()) {
        (_, Some(n)) => Some(n),
        // The legacy completions API defaults to 16 tokens.
        (Kind::Completion, None) => Some(16),
        (Kind::Chat, None) => None,
    };
    let (events_tx, mut events) = mpsc::unbounded_channel();
    model
        .jobs
        .send(Job {
            prompt,
            options,
            max_tokens,
            events: events_tx,
        })
        .map_err(|_| ApiError::internal("the model thread has stopped"))?;
    let meta = Meta {
        id: response_id(kind.id_prefix()),
        created: unix_now(),
        model: model.id.clone(),
        fingerprint: format!("webslm-{}", env!("CARGO_PKG_VERSION")),
    };

    if !common.stream {
        let mut text = String::new();
        while let Some(event) = events.recv().await {
            match event {
                Event::Text(delta) => text.push_str(&delta),
                Event::Done {
                    finish,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    let body = kind.response(
                        &meta,
                        &text,
                        finish_reason(finish),
                        usage(prompt_tokens, completion_tokens),
                    );
                    return Ok(Json(body).into_response());
                }
                Event::Error(e) => return Err(e),
            }
        }
        return Err(ApiError::internal("generation stopped unexpectedly"));
    }

    // Wait for the first event so request errors (prompt too long...) are
    // still reported with a proper status code.
    let first = events
        .recv()
        .await
        .ok_or_else(|| ApiError::internal("generation stopped unexpectedly"))?;
    if let Event::Error(e) = first {
        return Err(e);
    }
    let include_usage = common.include_usage();
    let stream = sse_stream(kind, meta, first, events, include_usage);
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// State of an SSE response.
struct SseState {
    kind: Kind,
    meta: Meta,
    pending: Option<Event>,
    events: mpsc::UnboundedReceiver<Event>,
    include_usage: bool,
    sent_first: bool,
    /// Messages to send before reading the next event.
    queue: std::collections::VecDeque<String>,
    finished: bool,
}

fn sse_stream(
    kind: Kind,
    meta: Meta,
    first: Event,
    events: mpsc::UnboundedReceiver<Event>,
    include_usage: bool,
) -> impl Stream<Item = Result<SseEvent, std::convert::Infallible>> {
    let state = SseState {
        kind,
        meta,
        pending: Some(first),
        events,
        include_usage,
        sent_first: false,
        queue: Default::default(),
        finished: false,
    };
    stream::unfold(state, |mut s| async move {
        loop {
            if let Some(data) = s.queue.pop_front() {
                return Some((Ok(SseEvent::default().data(data)), s));
            }
            if s.finished {
                return None;
            }
            let event = match s.pending.take() {
                Some(event) => event,
                None => match s.events.recv().await {
                    Some(event) => event,
                    None => {
                        // The model thread went away mid-generation.
                        s.finished = true;
                        let error = ApiError::internal("generation stopped unexpectedly");
                        s.queue.push_back(error.body().to_string());
                        continue;
                    }
                },
            };
            let first = !s.sent_first;
            s.sent_first = true;
            match event {
                Event::Text(text) => {
                    let chunk = s.kind.chunk(&s.meta, Some(&text), None, first);
                    s.queue.push_back(chunk.to_string());
                }
                Event::Done {
                    finish,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    let text = (first && s.kind == Kind::Chat).then_some("");
                    let mut chunk = s
                        .kind
                        .chunk(&s.meta, text, Some(finish_reason(finish)), first);
                    let usage = usage(prompt_tokens, completion_tokens);
                    if s.include_usage {
                        s.queue.push_back(chunk.to_string());
                        let mut last = s.kind.chunk(&s.meta, None, None, false);
                        last["choices"] = json!([]);
                        last["usage"] = usage;
                        s.queue.push_back(last.to_string());
                    } else {
                        chunk["usage"] = usage;
                        s.queue.push_back(chunk.to_string());
                    }
                    s.queue.push_back("[DONE]".to_owned());
                    s.finished = true;
                }
                Event::Error(error) => {
                    s.queue.push_back(error.body().to_string());
                    s.finished = true;
                }
            }
        }
    })
}

async fn chat_completions(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let result = async {
        let request: ChatRequest = parse_json(&body)?;
        let messages = chat_messages(request.messages)?;
        respond(&state, Kind::Chat, request.common, Prompt::Chat(messages)).await
    }
    .await;
    result.unwrap_or_else(IntoResponse::into_response)
}

async fn completions(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let result = async {
        let request: CompletionRequest = parse_json(&body)?;
        let prompt = match request.prompt {
            PromptField::One(text) => text,
            PromptField::Many(mut list) if list.len() == 1 => list.remove(0),
            PromptField::Many(_) => {
                return Err(ApiError::bad_request(
                    "Only one prompt per request is supported",
                    Some("prompt"),
                ));
            }
            PromptField::Tokens(tokens) => {
                return Err(ApiError::bad_request(
                    format!(
                        "Token-id prompts are not supported (got {} ids); send text",
                        tokens.len()
                    ),
                    Some("prompt"),
                ));
            }
        };
        respond(
            &state,
            Kind::Completion,
            request.common,
            Prompt::Text(prompt),
        )
        .await
    }
    .await;
    result.unwrap_or_else(IntoResponse::into_response)
}

/// Compares in time independent of where the strings differ.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn require_api_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    request: Request,
    next: Next,
) -> Response {
    if let Some(key) = &state.api_key {
        let given = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(str::trim);
        if !given.is_some_and(|g| constant_time_eq(g.as_bytes(), key.as_bytes())) {
            return ApiError::unauthorized().into_response();
        }
    }
    next.run(request).await
}

async fn not_found() -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        message: "Unknown route; this server implements /v1/models, /v1/chat/completions, /v1/completions and /health".to_owned(),
        kind: "invalid_request_error",
        param: None,
        code: Some("unknown_url"),
    }
}

/// The HTTP routes.
fn router(state: Arc<AppState>, cors: bool) -> Router {
    let api = Router::new()
        .route("/models", get(list_models))
        .route("/chat/completions", post(chat_completions))
        .route("/completions", post(completions))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_api_key,
        ));
    let app = Router::new()
        .route("/health", get(health))
        .nest("/v1", api)
        .fallback(not_found)
        .with_state(state);
    if cors {
        app.layer(tower_http::cors::CorsLayer::permissive())
    } else {
        app
    }
}

/// Loads the models (each on its own thread) and starts serving on the
/// current Tokio runtime. `shutdown` resolving stops the server gracefully.
pub async fn start(
    models: Vec<ModelSpec>,
    options: ServerOptions,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> CliResult<RunningServer> {
    let mut served = Vec::with_capacity(models.len());
    for spec in models {
        let opts = options.clone();
        let handle = tokio::task::spawn_blocking(move || {
            spawn_model(spec, &opts).map_err(|e| e.to_string())
        })
        .await?
        .map_err(CliError::from)?;
        served.push(handle);
    }
    let state = Arc::new(AppState {
        models: served,
        api_key: options.api_key.clone().filter(|k| !k.is_empty()),
    });
    let listener = tokio::net::TcpListener::bind(options.addr).await?;
    let addr = listener.local_addr()?;
    let app = router(state, options.cors);
    let (tx, rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = rx => {}
                    () = shutdown => {}
                }
            })
            .await
    });
    Ok(RunningServer {
        addr,
        shutdown: Some(tx),
        task,
    })
}

/// Resolves to `()` on Ctrl-C or SIGTERM.
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
    eprintln!("shutting down: finishing in-flight requests");
}

/// `webslm serve`.
pub fn run_cli(args: ServeArgs) -> CliResult {
    let adapter = args
        .adapter
        .as_deref()
        .map(|a| locate_adapter(a, args.adapter_scale))
        .transpose()?;
    let mut specs = Vec::new();
    for repo in &args.repos {
        let located = locate(repo)?;
        if specs.iter().any(|s: &ModelSpec| s.id == located.id) {
            return Err(format!("{} is listed twice", located.id).into());
        }
        specs.push(ModelSpec {
            id: located.id,
            dir: located.dir,
            adapter: adapter.clone(),
        });
    }
    let host = args.host.trim_start_matches('[').trim_end_matches(']');
    let ip: std::net::IpAddr = host
        .parse()
        .map_err(|_| format!("--host `{}` is not an IP address", args.host))?;
    let options = ServerOptions {
        addr: SocketAddr::new(ip, args.port),
        api_key: args.api_key.clone(),
        weight_format: args.quant,
        max_concurrent: args.max_concurrent as usize,
        context_length: args.ctx,
        cors: args.cors,
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("webslm-http")
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let ids: Vec<String> = specs.iter().map(|s| s.id.clone()).collect();
        let with_adapter = adapter
            .as_ref()
            .map(|a| format!(", adapter {} at scale {}", a.id, a.scale))
            .unwrap_or_default();
        eprintln!(
            "loading {} ({}, {} CPU threads{with_adapter})",
            ids.join(", "),
            options.weight_format,
            webslm_cpu::num_threads()
        );
        let auth = options.api_key.is_some();
        let server = start(specs, options, shutdown_signal()).await?;
        eprintln!(
            "serving {} on http://{} (OpenAI API at /v1{})",
            ids.join(", "),
            server.addr,
            if auth { ", API key required" } else { "" }
        );
        server.wait().await
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_have_the_openai_shape() {
        let e = ApiError::bad_request("bad", Some("n"));
        assert_eq!(
            e.body(),
            json!({"error": {"message": "bad", "type": "invalid_request_error", "param": "n", "code": null}})
        );
        assert_eq!(ApiError::unauthorized().status, StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn parses_request_fields() {
        let body = Bytes::from(
            json!({
                "model": "m", "messages": [
                    {"role": "developer", "content": "be brief"},
                    {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "!"}]},
                    {"role": "assistant", "content": null}
                ],
                "max_completion_tokens": 5, "stop": "x", "temperature": 0,
                "top_k": 3, "seed": 7, "chat_template_kwargs": {"enable_thinking": false},
                "presence_penalty": 0.5
            })
            .to_string(),
        );
        let request: ChatRequest = parse_json(&body).unwrap();
        let messages = chat_messages(request.messages).unwrap();
        assert_eq!(messages[0], ChatMessage::system("be brief"));
        assert_eq!(messages[1], ChatMessage::user("hi!"));
        assert_eq!(messages[2], ChatMessage::assistant(""));
        let options = request.common.options(&SamplingParams::greedy()).unwrap();
        assert_eq!(request.common.max_tokens(), Some(5));
        assert_eq!(options.stop, ["x"]);
        assert_eq!(options.sampling.top_k, 3);
        assert_eq!(options.sampling.seed, Some(7));
        assert_eq!(options.template_kwargs["enable_thinking"], json!(false));
    }

    #[test]
    fn rejects_unsupported_fields() {
        let check = |extra: Value| {
            let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let request: ChatRequest = parse_json(&Bytes::from(body.to_string())).unwrap();
            request.common.options(&SamplingParams::greedy())
        };
        assert!(check(json!({})).is_ok());
        assert!(check(json!({"n": 1})).is_ok());
        assert_eq!(
            check(json!({"n": 2})).unwrap_err().param.as_deref(),
            Some("n")
        );
        assert!(check(json!({"temperature": 3})).is_err());
        assert!(check(json!({"stop": ["a", "b", "c", "d", "e"]})).is_err());
        assert!(check(json!({"tools": [{"type": "function"}]})).is_err());
        assert!(check(json!({"logprobs": true})).is_err());
        let image = json!([{"role": "user", "content": [{"type": "image_url"}]}]);
        let messages: Vec<RequestMessage> = serde_json::from_value(image).unwrap();
        assert!(chat_messages(messages).is_err());
        assert!(chat_messages(Vec::new()).is_err());
        assert!(parse_json::<ChatRequest>(&Bytes::from_static(b"{")).is_err());
    }

    #[test]
    fn response_ids_are_unique() {
        let a = response_id("chatcmpl");
        let b = response_id("chatcmpl");
        assert!(a.starts_with("chatcmpl-"));
        assert_ne!(a, b);
        assert!(constant_time_eq(b"key", b"key"));
        assert!(!constant_time_eq(b"key", b"kez"));
        assert!(!constant_time_eq(b"key", b"keys"));
    }
}
