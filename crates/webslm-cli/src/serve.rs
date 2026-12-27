//! `webslm serve`: an OpenAI-compatible HTTP API.
//!
//! Routes: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` and
//! `POST /v1/completions` (both with `stream: true` server-sent events) for
//! language models, `POST /v1/embeddings` for encoders (BERT, ModernBERT,
//! model2vec: `input` a string, a list of strings, or token ids;
//! `encoding_format` `float` or `base64`), `POST /v1/images/generations`
//! for text-to-image models (diffusers pipelines, see [`images`]), and
//! `POST /v1/audio/transcriptions` and `/v1/audio/translations` for speech
//! recognition models (Whisper: OpenAI's multipart form, `file`, `model`,
//! `language`, `response_format` `json`, `text`, `verbose_json`, `srt` or
//! `vtt`; WAV files natively, other formats through ffmpeg). Each route
//! answers 400 for a model of another kind; `/v1/models` lists them all,
//! encoders with `"embedding": true` and their `dimensions`, speech models
//! with `"transcription": true`.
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
//! kernels of every CPU model share one thread pool; with `--device auto`
//! or `gpu`, a model may run on the GPU instead (its own device per model),
//! which `/v1/models` reports.
//!
//! A client that disconnects (or drops a stream) cancels its generation
//! before the next token, and a request still waiting is skipped.
//!
//! The images, videos and audio of a request are decoded when its turn
//! comes, not while it waits: decoded media is many times larger than the
//! files. The files behind `http(s):` URLs are downloaded before the request
//! is queued, so that a slow one only delays its own request. The waiting
//! files themselves, those being downloaded and the large bodies being
//! received take at most [`MAX_WAITING_MEDIA_BYTES`]; a request past it is
//! refused with a 503 (`server_overloaded`). What can be checked without
//! decoding still answers 400 at once, and a body past the limit of its
//! route a 413 (`request_too_large`).
//!
//! A model can be served with a PEFT LoRA adapter applied at load
//! (`--adapter`, unmerged unless `--adapter-mode merged`); `/v1/models`
//! reports it.

use std::cell::RefCell;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{FromRequest, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream, StreamExt};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use webslm_core::{ChatMessage, GenerationConfig, JsonGrammar, Media, SamplingParams, Tokenizer};
use webslm_models::{
    EmbedOptions, Embeddings, EncoderModel, FinishReason, GenerateOptions, LanguageModel,
    LoopDetection, MediaOptions, PrefixCache, Session, Speculative, SpeechModel, Task,
    ThinkingBudget, TranscribeOptions, Transcription,
};
use webslm_ops::Backend;

use crate::args::{PrefixCacheMode, Quant, ServeArgs};
use crate::model::{
    AdapterSpec, CheckpointSampling, Device, LoadRequest, QuantizedRoot, describe_quantized, load,
    locate, locate_adapter,
};
use crate::{CliError, CliResult};

mod images;

/// Server settings.
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// Address to bind (port 0 picks a free one).
    pub addr: SocketAddr,
    /// Bearer key required on `/v1` routes.
    pub api_key: Option<String>,
    /// Weight format of every model (`auto` decides per model).
    pub weight_format: Quant,
    /// Activations against quantized weights, for every model.
    pub activations: webslm_models::Activations,
    /// Generations interleaved per model.
    pub max_concurrent: usize,
    /// Context length of every session (`None`: model default).
    pub context_length: Option<usize>,
    /// How full-attention layers store their KV caches, for every model.
    pub kv_cache: webslm_models::KvCacheOptions,
    /// Opt-in KV eviction past a budget of positions, for every model.
    pub kv_eviction: Option<webslm_models::KvEviction>,
    /// Answer CORS preflights and allow any origin.
    pub cors: bool,
    /// Where each model runs (`auto` decides per model).
    pub device: Device,
    /// Fetch the `http(s):` URLs of `image_url` / `video_url` parts (from
    /// public addresses only); without it only `data:` URLs are taken.
    pub allow_media_urls: bool,
    /// Speculative decoding of requests that do not set `speculative`.
    pub speculative: Speculative,
    /// The prefix KV cache shared by every model (`None`: off).
    pub prefix_cache: Option<webslm_native::prefix::SharedStore>,
}

/// A model to serve.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    /// API model id.
    pub id: String,
    /// Checkpoint directory.
    pub dir: PathBuf,
    /// LoRA adapter applied at load.
    pub adapter: Option<AdapterSpec>,
    /// Converted-weight cache (Hub snapshots).
    pub quantized_dir: Option<QuantizedRoot>,
}

/// A running server; dropping it does not stop it, call
/// [`RunningServer::shutdown`].
pub struct RunningServer {
    /// The bound address.
    pub addr: SocketAddr,
    /// `(model id, device)` of each served model.
    devices: Vec<(String, String)>,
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

    /// `(model id, device)` of each served model.
    pub fn models(&self) -> &[(String, String)] {
        &self.devices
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
    /// Messages, and the images and videos of their parts, in order.
    Chat(Vec<ChatMessage>, Vec<MediaFile>),
    Text(String),
}

/// A generation request sent to a model thread.
struct Job {
    prompt: Prompt,
    /// The room its media takes until it is decoded.
    room: OwnedSemaphorePermit,
    options: GenerateOptions,
    /// `max_tokens` from the request; `None` fills the context.
    max_tokens: Option<usize>,
    events: mpsc::UnboundedSender<Event>,
}

/// A token and its log-probability, as the OpenAI API reports them.
#[derive(Debug, Clone, PartialEq)]
struct TokenLogprob {
    /// The token's text (`bytes` lossily decoded).
    token: String,
    bytes: Vec<u8>,
    logprob: f32,
}

/// The log-probabilities of one generated token.
#[derive(Debug, Clone, PartialEq)]
struct Logprobs {
    /// Characters of text decoded before the token (`text_offset` of
    /// completions).
    text_offset: usize,
    chosen: TokenLogprob,
    top: Vec<TokenLogprob>,
}

/// Log-probabilities of the tokens whose text is held back, because it may
/// start a stop string: they are sent with that text, or never.
#[derive(Default)]
struct HeldLogprobs {
    entries: Vec<Logprobs>,
    /// Characters of text sent so far.
    sent: usize,
}

impl HeldLogprobs {
    /// Adds the entry of a token, and takes those of the tokens that start
    /// before the end of the text sent, `text` included.
    fn push(&mut self, entry: Option<Logprobs>, text: &str) -> Vec<Logprobs> {
        self.entries.extend(entry);
        self.sent += text.chars().count();
        let ready = self.entries.partition_point(|e| e.text_offset < self.sent);
        self.entries.drain(..ready).collect()
    }
}

/// Progress of a job, sent back to the HTTP handler.
#[derive(Debug)]
enum Event {
    /// Text of the answer (possibly empty) and, when requested, the
    /// log-probabilities of the tokens that start in it.
    Token {
        text: String,
        logprobs: Vec<Logprobs>,
    },
    Done {
        finish: FinishReason,
        usage: Usage,
    },
    Error(ApiError),
}

/// What an embedding request sends to an encoder's thread.
struct EmbedJob {
    input: EmbedInput,
    reply: oneshot::Sender<Result<Embeddings, ApiError>>,
}

/// Texts, or token ids (one sequence per input).
#[derive(Debug, Clone, PartialEq)]
enum EmbedInput {
    Texts(Vec<String>),
    Tokens(Vec<Vec<u32>>),
}

/// What a transcription request sends to a speech model's thread.
struct TranscribeJob {
    /// The audio file, decoded when the job's turn comes.
    data: Vec<u8>,
    /// Its name, for messages.
    name: String,
    /// The room `data` takes until it is decoded.
    room: OwnedSemaphorePermit,
    options: TranscribeOptions,
    reply: oneshot::Sender<Result<Transcription, ApiError>>,
}

/// Where a model thread takes its work.
enum Worker {
    Language(mpsc::UnboundedSender<Job>),
    /// An encoder, and the length of its embeddings.
    Encoder {
        jobs: mpsc::UnboundedSender<EmbedJob>,
        dimensions: usize,
    },
    /// A speech recognition model.
    Speech(mpsc::UnboundedSender<TranscribeJob>),
}

impl Worker {
    /// The route a model of this kind answers, for errors.
    fn route(&self) -> &'static str {
        match self {
            Self::Language(_) => "/v1/chat/completions",
            Self::Encoder { .. } => "/v1/embeddings",
            Self::Speech(_) => "/v1/audio/transcriptions",
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Language(_) => "a language model",
            Self::Encoder { .. } => "an embedding model",
            Self::Speech(_) => "a speech recognition model",
        }
    }
}

/// The handle HTTP handlers use to reach a model thread.
struct ModelHandle {
    id: String,
    created: u64,
    context_length: usize,
    /// Sampling defaults: the model card's, else `generation_config.json`'s.
    defaults: CheckpointSampling,
    /// The adapter, as listed by `/v1/models`.
    adapter: Option<Value>,
    /// The device it runs on, e.g. `"cpu (avx2, 4 threads)"`.
    device: String,
    /// The KV cache settings, as listed by `/v1/models` (null for an
    /// encoder).
    kv_cache: Value,
    worker: Worker,
}

/// What a model thread reports once its model is loaded.
struct ReadyModel {
    context_length: usize,
    defaults: CheckpointSampling,
    adapter: Option<Value>,
    device: String,
    kv_cache: Value,
    /// The embedding length of an encoder.
    dimensions: Option<usize>,
}

/// The `/v1/models` description of an adapter.
fn adapter_json<B: Backend>(spec: Option<&AdapterSpec>, lm: &LanguageModel<B>) -> Option<Value> {
    spec.zip(lm.adapter()).map(|(spec, report)| {
        json!({
            "id": spec.id,
            "scale": report.scale,
            "rank": report.rank,
            "modules": report.modules.len(),
            "mode": report.mode.as_str(),
        })
    })
}

/// Loads `spec` on a new thread and serves its jobs there. Returns once the
/// model is loaded.
fn spawn_model(spec: ModelSpec, options: &ServerOptions) -> CliResult<ModelHandle> {
    if webslm_native::is_encoder(&spec.dir) {
        return spawn_encoder(spec, options);
    }
    if webslm_native::is_speech(&spec.dir) {
        return spawn_speech(spec, options);
    }
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<ReadyModel, String>>();
    let (jobs_tx, jobs_rx) = mpsc::unbounded_channel::<Job>();
    let request = LoadRequest {
        dir: spec.dir.clone(),
        format: options.weight_format,
        activations: options.activations,
        context_length: options.context_length,
        kv_cache: options.kv_cache,
        kv_eviction: options.kv_eviction,
        adapter: spec.adapter.clone(),
        device: options.device,
        quantized_dir: spec.quantized_dir.clone(),
        deterministic: false,
        vision: true,
        mtp: options.speculative.loads_mtp(),
    };
    let max_concurrent = options.max_concurrent.max(1);
    let prefix_store = options.prefix_cache.clone();
    let id = spec.id.clone();
    std::thread::Builder::new()
        .name(format!("model {}", spec.id))
        .spawn(move || {
            // GPU devices are not `Send`: the model is loaded on the thread
            // that runs it.
            let loaded = match load(&request) {
                Ok(loaded) => loaded,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            if let Some(line) = loaded.quantized.as_ref().and_then(describe_quantized) {
                eprintln!("{id}: {line}");
            }
            if let Some(note) = &loaded.note {
                eprintln!("{id}: {note}");
            }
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
            let fingerprint = webslm_native::prefix::fingerprint_parts(&request, &loaded);
            let device = loaded.device;
            let adapter = request.adapter.as_ref();
            let local = tokio::task::LocalSet::new();
            crate::with_engine!(loaded.engine, lm => {
                let prefix = prefix_store.as_ref().map(|store| {
                    webslm_native::prefix::prefix_cache(&lm, &fingerprint, store.local())
                });
                let memory = lm.model.memory_report();
                eprintln!("{id}: memory: {}", memory.describe());
                let _ = ready_tx.send(Ok(ReadyModel {
                    kv_cache: json!({
                        "type": memory.kv_cache.dtype.as_str(),
                        "residual": memory.kv_cache.dtype.is_quantized()
                            .then(|| memory.kv_cache.residual_positions()),
                        "budget": memory.kv_budget,
                    }),
                    context_length: lm.model.context_length(),
                    defaults: CheckpointSampling::new(
                        Some(&id),
                        &lm.config.model_type,
                        &lm.generation_config,
                    ),
                    adapter: adapter_json(adapter, &lm),
                    device,
                    dimensions: None,
                }));
                local.block_on(
                    &runtime,
                    model_loop(Rc::new(lm), jobs_rx, max_concurrent, prefix),
                );
            });
        })?;
    let ready = ready_rx
        .recv()
        .map_err(|_| format!("the thread loading {} stopped", spec.id))?
        .map_err(|e| format!("cannot load {}: {e}", spec.id))?;
    Ok(ModelHandle {
        id: spec.id,
        created: unix_now(),
        context_length: ready.context_length,
        defaults: ready.defaults,
        adapter: ready.adapter,
        device: ready.device,
        kv_cache: ready.kv_cache,
        worker: Worker::Language(jobs_tx),
    })
}

/// Loads the encoder of `spec` on a new thread and serves its embedding
/// requests there, one at a time (each embeds all its inputs in batches).
/// The adapter, context length and KV cache options of `serve` do not
/// apply to encoders (they have no KV cache).
fn spawn_encoder(spec: ModelSpec, options: &ServerOptions) -> CliResult<ModelHandle> {
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<ReadyModel, String>>();
    let (jobs_tx, mut jobs_rx) = mpsc::unbounded_channel::<EmbedJob>();
    if spec.adapter.is_some() {
        eprintln!(
            "{}: an embedding model, served without the adapter",
            spec.id
        );
    }
    let request = LoadRequest {
        dir: spec.dir.clone(),
        format: options.weight_format,
        activations: options.activations,
        context_length: None,
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: None,
        adapter: None,
        device: options.device,
        quantized_dir: None,
        deterministic: false,
        vision: false,
        mtp: false,
    };
    let id = spec.id.clone();
    std::thread::Builder::new()
        .name(format!("model {}", spec.id))
        .spawn(move || {
            let loaded = match webslm_native::load_encoder(&request) {
                Ok(loaded) => loaded,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            if let Some(note) = &loaded.note {
                eprintln!("{id}: {note}");
            }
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
            let device = format!("{} ({})", loaded.device, loaded.format.as_str());
            webslm_native::with_encoder!(loaded.engine, encoder => {
                let _ = ready_tx.send(Ok(ReadyModel {
                    context_length: encoder.max_length().unwrap_or(0),
                    defaults: CheckpointSampling::new(
                        None,
                        &encoder.config.model_type,
                        &GenerationConfig::default(),
                    ),
                    adapter: None,
                    device,
                    kv_cache: Value::Null,
                    dimensions: Some(encoder.dimensions()),
                }));
                runtime.block_on(async {
                    while let Some(job) = jobs_rx.recv().await {
                        // A client gone while waiting: skip its request.
                        if job.reply.is_closed() {
                            continue;
                        }
                        let result = embed(&encoder, &job.input).await;
                        let _ = job.reply.send(result);
                    }
                });
            });
        })?;
    let ready = ready_rx
        .recv()
        .map_err(|_| format!("the thread loading {} stopped", spec.id))?
        .map_err(|e| format!("cannot load {}: {e}", spec.id))?;
    Ok(ModelHandle {
        id: spec.id,
        created: unix_now(),
        context_length: ready.context_length,
        defaults: ready.defaults,
        adapter: None,
        device: ready.device,
        kv_cache: Value::Null,
        worker: Worker::Encoder {
            jobs: jobs_tx,
            dimensions: ready.dimensions.unwrap_or(0),
        },
    })
}

/// Loads the speech model of `spec` on a new thread and serves its
/// transcription requests there, one at a time. The adapter, context
/// length and KV cache options of `serve` do not apply.
fn spawn_speech(spec: ModelSpec, options: &ServerOptions) -> CliResult<ModelHandle> {
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<ReadyModel, String>>();
    let (jobs_tx, mut jobs_rx) = mpsc::unbounded_channel::<TranscribeJob>();
    if spec.adapter.is_some() {
        eprintln!(
            "{}: a speech recognition model, served without the adapter",
            spec.id
        );
    }
    let request = LoadRequest {
        dir: spec.dir.clone(),
        format: options.weight_format,
        activations: options.activations,
        context_length: None,
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: None,
        adapter: None,
        device: options.device,
        quantized_dir: None,
        deterministic: false,
        vision: false,
        mtp: false,
    };
    let id = spec.id.clone();
    std::thread::Builder::new()
        .name(format!("model {}", spec.id))
        .spawn(move || {
            let loaded = match webslm_native::load_speech(&request) {
                Ok(loaded) => loaded,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            if let Some(note) = &loaded.note {
                eprintln!("{id}: {note}");
            }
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
            let device = format!("{} ({})", loaded.device, loaded.format.as_str());
            webslm_native::with_speech!(loaded.engine, model => {
                let _ = ready_tx.send(Ok(ReadyModel {
                    context_length: model.decoder().max_positions(),
                    defaults: CheckpointSampling::new(
                        None,
                        &model.config.model_type,
                        &GenerationConfig::default(),
                    ),
                    adapter: None,
                    device,
                    kv_cache: Value::Null,
                    dimensions: None,
                }));
                runtime.block_on(async {
                    while let Some(job) = jobs_rx.recv().await {
                        // A client gone while waiting: skip its request.
                        if job.reply.is_closed() {
                            continue;
                        }
                        transcribe(&model, job).await;
                    }
                });
            });
        })?;
    let ready = ready_rx
        .recv()
        .map_err(|_| format!("the thread loading {} stopped", spec.id))?
        .map_err(|e| format!("cannot load {}: {e}", spec.id))?;
    Ok(ModelHandle {
        id: spec.id,
        created: unix_now(),
        context_length: ready.context_length,
        defaults: ready.defaults,
        adapter: None,
        device: ready.device,
        kv_cache: Value::Null,
        worker: Worker::Speech(jobs_tx),
    })
}

/// Decodes and transcribes the audio of `job`, and answers it; a client
/// that disconnects stops it.
async fn transcribe<B: Backend>(model: &SpeechModel<B>, job: TranscribeJob) {
    let (data, name) = (job.data, job.name);
    let audio = tokio::task::spawn_blocking(move || crate::media::decode_audio(&data, &name))
        .await
        .map_err(ApiError::internal)
        .and_then(|audio| audio.map_err(|e| ApiError::bad_request(e, Some("file"))));
    drop(job.room);
    let result = match audio {
        Ok(audio) => model
            .transcribe(&audio, &job.options, |_| !job.reply.is_closed())
            .await
            .map_err(|e| match e {
                webslm_models::ModelError::UnsupportedTask(message) => {
                    ApiError::bad_request(message, Some("language"))
                }
                other => ApiError::internal(other),
            }),
        Err(e) => Err(e),
    };
    let _ = job.reply.send(result);
}

/// The embeddings of `input`, with the model's pooling and normalization.
async fn embed<B: Backend>(
    encoder: &EncoderModel<B>,
    input: &EmbedInput,
) -> Result<Embeddings, ApiError> {
    let options = EmbedOptions::default();
    let result = match input {
        EmbedInput::Texts(texts) => encoder.embed(texts, &options).await,
        EmbedInput::Tokens(ids) => {
            let max = encoder.max_length().unwrap_or(usize::MAX);
            if let Some(long) = ids.iter().find(|ids| ids.len() > max) {
                return Err(ApiError::bad_request(
                    format!(
                        "An input of {} tokens is longer than the model's {max}",
                        long.len()
                    ),
                    Some("input"),
                ));
            }
            encoder.embed_tokens(ids, &options).await
        }
    };
    result.map_err(|e| match e {
        webslm_models::ModelError::State(message) => ApiError::bad_request(message, Some("input")),
        other => ApiError::internal(other),
    })
}

/// Sessions not currently generating, reused for their KV caches.
type SessionPool<B> = Rc<RefCell<Vec<Session<B>>>>;

/// Takes jobs in order, running up to `max_concurrent` at once.
async fn model_loop<B: Backend + 'static>(
    lm: Rc<LanguageModel<B>>,
    mut jobs: mpsc::UnboundedReceiver<Job>,
    max_concurrent: usize,
    prefix: Option<PrefixCache>,
) {
    let slots = Arc::new(Semaphore::new(max_concurrent));
    let pool: SessionPool<B> = Rc::new(RefCell::new(Vec::new()));
    while let Some(job) = jobs.recv().await {
        // Waiting here keeps the queue FIFO.
        let Ok(permit) = Arc::clone(&slots).acquire_owned().await else {
            break;
        };
        let lm = Rc::clone(&lm);
        let pool = Rc::clone(&pool);
        let prefix = prefix.clone();
        tokio::task::spawn_local(async move {
            run_job(&lm, &pool, prefix.as_ref(), job).await;
            drop(permit);
        });
    }
    // Let running generations finish before the runtime goes away.
    let _ = slots.acquire_many(max_concurrent as u32).await;
}

/// Picks the pooled session sharing the longest prefix with `ids` (or a new
/// one).
fn take_session<B: Backend>(
    lm: &Rc<LanguageModel<B>>,
    pool: &SessionPool<B>,
    prefix: Option<&PrefixCache>,
    ids: &[u32],
) -> Result<Session<B>, ApiError> {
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
        None => {
            let mut session = Session::new(Rc::clone(lm)).map_err(ApiError::internal)?;
            session.set_prefix_cache(prefix.cloned());
            Ok(session)
        }
    }
}

/// Tokenizes the prompt the way `Session::chat` / `Session::complete` do.
fn prompt_ids<B: Backend>(
    lm: &LanguageModel<B>,
    prompt: &Prompt,
    media: &[Media],
    template_kwargs: &Map<String, Value>,
) -> Result<Vec<u32>, ApiError> {
    let ids = match prompt {
        Prompt::Chat(messages, _) if !media.is_empty() => {
            // The processor expands each image into its tokens.
            return lm
                .media_prompt(messages, media, template_kwargs, &MediaOptions::default())
                .map(|prompt| prompt.ids)
                .map_err(|e| ApiError::bad_request(e.to_string(), Some("messages")));
        }
        Prompt::Chat(messages, _) => {
            let text = lm
                .render_chat(messages, template_kwargs)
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

async fn run_job<B: Backend>(
    lm: &Rc<LanguageModel<B>>,
    pool: &SessionPool<B>,
    prefix: Option<&PrefixCache>,
    mut job: Job,
) {
    if job.events.is_closed() {
        return; // The client left while the request was queued.
    }
    let media = match &mut job.prompt {
        Prompt::Chat(_, files) => decode_media(std::mem::take(files)).await,
        Prompt::Text(_) => Ok(Vec::new()),
    };
    drop(job.room);
    let prepared = media.and_then(|media| {
        let ids = prompt_ids(lm, &job.prompt, &media, &job.options.template_kwargs)?;
        Ok((media, ids))
    });
    let (media, ids) = match prepared {
        Ok(prepared) => prepared,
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
    // Where the prefix cache stores the state on the way: the end of the
    // system prompt and of the history of a conversation.
    let marks = match (&job.prompt, prefix) {
        (Prompt::Chat(messages, _), Some(_)) if media.is_empty() => {
            lm.prefix_marks(messages, &job.options.template_kwargs, &ids)
        }
        _ => Vec::new(),
    };
    let mut session = match take_session(lm, pool, prefix, &ids) {
        Ok(s) => s,
        Err(e) => {
            let _ = job.events.send(Event::Error(e));
            return;
        }
    };
    let media = match job.prompt {
        Prompt::Chat(messages, _) if !media.is_empty() => Some((messages, media)),
        _ => None,
    };
    let result = generate(&mut session, ids, &marks, media, job.options, &job.events).await;
    match result {
        Ok(()) => pool.borrow_mut().push(session),
        Err(e) => {
            // The state may be half-updated: drop the session.
            let _ = job.events.send(Event::Error(e));
        }
    }
}

/// The OpenAI form of a token's log-probability.
fn token_logprob(tokenizer: &Tokenizer, token: u32, logprob: f32) -> TokenLogprob {
    let bytes = tokenizer.token_bytes(token).unwrap_or_else(|| {
        tokenizer
            .decode(&[token], false)
            .unwrap_or_default()
            .into_bytes()
    });
    TokenLogprob {
        token: String::from_utf8_lossy(&bytes).into_owned(),
        bytes,
        logprob,
    }
}

/// Prompt tokens run between two checks for a client that left.
const PREFILL_CHUNK: usize = 256;

async fn generate<B: Backend>(
    session: &mut Session<B>,
    ids: Vec<u32>,
    marks: &[usize],
    media: Option<(Vec<ChatMessage>, Vec<Media>)>,
    options: GenerateOptions,
    events: &mpsc::UnboundedSender<Event>,
) -> Result<(), ApiError> {
    let lm = Rc::clone(session.model());
    let mut generation = match &media {
        // The images are encoded when the prefill reaches them.
        Some((messages, media)) => {
            session.chat_with_media(messages, media, &MediaOptions::default(), options)
        }
        None => session.tokens(ids, options),
    }
    .map_err(ApiError::internal)?;
    generation.cache_prefix_at(marks);
    // A long prompt runs in pieces, so that a client leaving (and the other
    // running generations) need not wait for all of it.
    loop {
        if events.is_closed() {
            return Ok(());
        }
        let before = generation.prefill(0).await.map_err(ApiError::internal)?;
        let (done, total) = generation
            .prefill(PREFILL_CHUNK)
            .await
            .map_err(ApiError::internal)?;
        if done == before.0 || done + 1 >= total {
            break;
        }
        tokio::task::yield_now().await;
    }
    let mut held = HeldLogprobs::default();
    loop {
        if events.is_closed() {
            return Ok(()); // Cancelled by the client.
        }
        let step = generation.next().await.map_err(ApiError::internal)?;
        let Some(step) = step else { break };
        // The final stop token is not part of the answer, nor of its
        // log-probabilities.
        let is_stop_token = step.finish == Some(FinishReason::StopToken);
        let logprobs = match step.logprob {
            Some(logprob) if !is_stop_token => Some(Logprobs {
                text_offset: step.text_offset,
                chosen: token_logprob(&lm.tokenizer, step.token, logprob),
                top: step
                    .top_logprobs
                    .iter()
                    .map(|t| token_logprob(&lm.tokenizer, t.token, t.logprob))
                    .collect(),
            }),
            _ => None,
        };
        let logprobs = held.push(logprobs, &step.text);
        if (!step.text.is_empty() || !logprobs.is_empty())
            && events
                .send(Event::Token {
                    text: step.text,
                    logprobs,
                })
                .is_err()
        {
            return Ok(());
        }
        if step.finish.is_some() {
            break;
        }
        // Give the other running generations their turn.
        tokio::task::yield_now().await;
    }
    let stats = generation.stats();
    let finish = generation
        .finish_reason()
        .unwrap_or(FinishReason::MaxTokens);
    // What is left is the stop string, or tokens without text.
    if finish != FinishReason::StopString && !held.entries.is_empty() {
        let _ = events.send(Event::Token {
            text: String::new(),
            logprobs: held.entries,
        });
    }
    let _ = events.send(Event::Done {
        finish,
        usage: Usage {
            prompt_tokens: stats.prompt_tokens,
            completion_tokens: stats.generated_tokens,
            drafted_tokens: stats.drafted_tokens,
            accepted_tokens: stats.accepted_tokens,
            cached_tokens: stats.reused_tokens,
        },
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

    /// A request body, or a part of it, of more than `limit` bytes.
    fn too_large(what: &str, limit: usize) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: format!("{what} holds more than {limit} bytes, the most this route takes"),
            kind: "invalid_request_error",
            param: None,
            code: Some("request_too_large"),
        }
    }

    /// A body that stopped coming, or came too slowly ([`UploadTimes`]).
    fn upload_timeout() -> Self {
        Self {
            status: StatusCode::REQUEST_TIMEOUT,
            message: "The request body stopped coming, or took too long".to_owned(),
            kind: "invalid_request_error",
            param: None,
            code: Some("request_timeout"),
        }
    }

    /// No room left for the media of one more waiting request; OpenAI's
    /// clients retry a 503 on their own.
    fn overloaded() -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: format!(
                "The server is overloaded: other requests hold up to {} MiB of images, videos and audio, or make {MAX_DOWNLOADS} downloads; try again later",
                MAX_WAITING_MEDIA_BYTES >> 20
            ),
            kind: "server_error",
            param: None,
            code: Some("server_overloaded"),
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
    /// `{"url": ...}` (or the URL as a string) of an `image_url` part.
    #[serde(default)]
    image_url: Option<UrlField>,
    /// `{"url": ...}` of a `video_url` part (an extension, as in vLLM).
    #[serde(default)]
    video_url: Option<UrlField>,
}

/// `{"url": "...", "detail": ...}`, or the URL alone.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum UrlField {
    Object { url: String },
    Url(String),
}

impl UrlField {
    fn url(&self) -> &str {
        match self {
            Self::Object { url } | Self::Url(url) => url,
        }
    }
}

/// Where an image or video of a request comes from: a `data:` or
/// `http(s):` URL.
#[derive(Debug, Clone, PartialEq, Eq)]
enum MediaSource {
    Image(String),
    Video(String),
}

impl MediaSource {
    fn url(&self) -> &str {
        match self {
            Self::Image(url) | Self::Video(url) => url,
        }
    }

    /// The file `bytes` that was behind the URL; for an image, what its
    /// header tells is checked.
    fn file(&self, bytes: Vec<u8>) -> Result<MediaFile, String> {
        match self {
            Self::Image(_) => webslm_core::Image::read_size(&bytes)
                .map(|_| MediaFile::Image(bytes))
                .map_err(|e| e.to_string()),
            Self::Video(_) => Ok(MediaFile::Video(bytes)),
        }
    }
}

/// An image or video file, not decoded.
#[derive(Clone, PartialEq, Eq)]
enum MediaFile {
    Image(Vec<u8>),
    Video(Vec<u8>),
}

impl std::fmt::Debug for MediaFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, bytes) = match self {
            Self::Image(bytes) => ("image", bytes),
            Self::Video(bytes) => ("video", bytes),
        };
        write!(f, "{kind} of {} bytes", bytes.len())
    }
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
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    response_format: Option<Value>,
    /// Extension (as in vLLM): token ids that end the generation.
    #[serde(default)]
    stop_token_ids: Option<Vec<u32>>,
    /// Extension: most tokens of a reasoning block (`<think>`) before it is
    /// closed.
    #[serde(default)]
    thinking_budget: Option<usize>,
    /// Extension: stop when the answer starts repeating itself.
    #[serde(default)]
    loop_detection: Option<bool>,
    /// Extension: speculative decoding, `"off"`, `"auto"`, a number of
    /// drafted tokens per pass, `"mtp"` or `"mtp:k"` (when the server
    /// loaded the MTP head: `--speculative auto` or `mtp`), or a boolean
    /// (default: the server's `--speculative`).
    #[serde(default)]
    speculative: Option<Value>,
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

/// Largest JSON body, not counting the `data:` URLs of a chat request.
const MAX_JSON_BYTES: usize = 2 << 20;

/// Largest body of a chat request: [`crate::media::MAX_MEDIA_BYTES`] of
/// images and videos in base64, and the rest of the request.
const MAX_CHAT_BYTES: usize =
    (crate::media::MAX_MEDIA_BYTES as usize).div_ceil(3) * 4 + MAX_JSON_BYTES;

/// Most bytes of a refused body received, and dropped, before the answer.
const MAX_DISCARDED_BYTES: usize = 256 << 20;

/// How long the server waits for the body of a request, which holds room
/// that other requests wait for.
#[derive(Debug, Clone, Copy)]
struct UploadTimes {
    /// Between two pieces of the body.
    idle: Duration,
    /// For all of it: the largest body needs 0.8 Mbit/s.
    total: Duration,
    /// For the rest of a refused body, before the answer.
    refused: Duration,
}

impl Default for UploadTimes {
    fn default() -> Self {
        Self {
            idle: Duration::from_secs(30),
            total: Duration::from_secs(15 * 60),
            refused: Duration::from_secs(10),
        }
    }
}

/// The body of a request, of at most `LIMIT` bytes.
struct RequestBody<const LIMIT: usize> {
    bytes: Bytes,
    /// The room a body of more than [`MAX_JSON_BYTES`] takes with the media
    /// of waiting requests; smaller ones take none.
    room: OwnedSemaphorePermit,
}

impl<const LIMIT: usize> FromRequest<Arc<AppState>> for RequestBody<LIMIT> {
    type Rejection = ApiError;

    async fn from_request(request: Request, state: &Arc<AppState>) -> Result<Self, ApiError> {
        let declared = request
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()?.parse().ok())
            .unwrap_or(0);
        let mut chunks = request.into_body().into_data_stream();
        let mut room = state.take_media_room(0)?;
        match read_body(&mut chunks, declared, LIMIT, state.upload_times, &mut room).await {
            Ok(bytes) => Ok(Self { bytes, room }),
            Err(e) => {
                drop(room);
                if e.status == StatusCode::REQUEST_TIMEOUT {
                    return Err(e);
                }
                // Most clients read the answer only once they have sent
                // their body: receive the rest, within reason, and drop it.
                let rest = async {
                    let mut left = MAX_DISCARDED_BYTES;
                    while let Some(Ok(chunk)) = chunks.next().await
                        && chunk.len() <= left
                    {
                        left -= chunk.len();
                    }
                };
                let _ = tokio::time::timeout(state.upload_times.refused, rest).await;
                Err(e)
            }
        }
    }
}

/// Receives a body of at most `limit` bytes, `declared` by its headers (0
/// when they do not tell), taking `room` for it before it is received, and
/// within `times`.
async fn read_body(
    chunks: &mut axum::body::BodyDataStream,
    declared: usize,
    limit: usize,
    times: UploadTimes,
    room: &mut OwnedSemaphorePermit,
) -> Result<Bytes, ApiError> {
    let deadline = Instant::now() + times.total;
    let mut body = Vec::new();
    let mut needed = declared;
    loop {
        if needed > limit {
            return Err(ApiError::too_large("The request body", limit));
        }
        if needed > MAX_JSON_BYTES && needed > room.num_permits() {
            resize_room(room, needed)?;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        let chunk = tokio::time::timeout(times.idle.min(left), chunks.next())
            .await
            .map_err(|_| ApiError::upload_timeout())?;
        let Some(chunk) = chunk else {
            return Ok(body.into());
        };
        let chunk =
            chunk.map_err(|e| ApiError::bad_request(format!("Invalid request body: {e}"), None))?;
        needed = needed.max(body.len() + chunk.len());
        if needed <= limit {
            body.extend_from_slice(&chunk);
        }
    }
}

/// Bytes of JSON escapes of `/` (`\\/`, as PHP writes base64) in `body`.
fn escaped_slashes(body: &[u8]) -> usize {
    body.windows(2).filter(|w| w == b"\\/").count()
}

/// Makes `room` hold exactly `bytes`, or fails when there is no more.
fn resize_room(room: &mut OwnedSemaphorePermit, bytes: usize) -> Result<(), ApiError> {
    let held = room.num_permits();
    if bytes <= held {
        drop(room.split(held - bytes));
        return Ok(());
    }
    room.merge(take_room(room.semaphore(), bytes - held)?);
    Ok(())
}

/// Takes room for `bytes` of media, one permit each.
fn take_room(room: &Arc<Semaphore>, bytes: usize) -> Result<OwnedSemaphorePermit, ApiError> {
    let bytes = u32::try_from(bytes).map_err(|_| ApiError::overloaded())?;
    Arc::clone(room)
        .try_acquire_many_owned(bytes)
        .map_err(|_| ApiError::overloaded())
}

fn parse_json<T: for<'de> Deserialize<'de>>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body)
        .map_err(|e| ApiError::bad_request(format!("Invalid request body: {e}"), None))
}

/// The messages of a request, and where their images and videos come
/// from (in order). `http(s):` media URLs are refused unless
/// `allow_media_urls`.
fn chat_messages(
    messages: Vec<RequestMessage>,
    allow_media_urls: bool,
) -> Result<(Vec<ChatMessage>, Vec<MediaSource>), ApiError> {
    if messages.is_empty() {
        return Err(ApiError::bad_request(
            "`messages` must not be empty",
            Some("messages"),
        ));
    }
    let mut sources = Vec::new();
    let messages = messages
        .into_iter()
        .map(|m| {
            // OpenAI's `developer` role plays the part of `system`.
            let role = if m.role == "developer" {
                "system".to_owned()
            } else {
                m.role
            };
            let parts = match m.content {
                None => return Ok(ChatMessage::new(role, "")),
                Some(Content::Text(text)) => return Ok(ChatMessage::new(role, text)),
                Some(Content::Parts(parts)) => parts,
            };
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                let missing_url = || {
                    ApiError::bad_request(
                        format!("a `{}` part needs a url", part.kind),
                        Some("messages"),
                    )
                };
                let checked = |url: &str| {
                    if !allow_media_urls && crate::media::is_remote_url(url) {
                        return Err(ApiError::bad_request(
                            crate::media::remote_refused(),
                            Some("messages"),
                        ));
                    }
                    Ok(url.to_owned())
                };
                match part.kind.as_str() {
                    "text" => out.push(webslm_core::ContentPart::Text(
                        part.text.clone().unwrap_or_default(),
                    )),
                    "image_url" => {
                        let url = part.image_url.as_ref().ok_or_else(missing_url)?;
                        sources.push(MediaSource::Image(checked(url.url())?));
                        out.push(webslm_core::ContentPart::Image);
                    }
                    "video_url" => {
                        let url = part.video_url.as_ref().ok_or_else(missing_url)?;
                        sources.push(MediaSource::Video(checked(url.url())?));
                        out.push(webslm_core::ContentPart::Video);
                    }
                    other => {
                        return Err(ApiError::bad_request(
                            format!(
                                "content parts of type `{other}` are not supported (text, image_url and video_url are)"
                            ),
                            Some("messages"),
                        ));
                    }
                }
            }
            // Text-only part lists are plain messages.
            Ok(
                if out
                    .iter()
                    .all(|p| matches!(p, webslm_core::ContentPart::Text(_)))
                {
                    let text: String = out
                        .iter()
                        .filter_map(|p| match p {
                            webslm_core::ContentPart::Text(t) => Some(t.as_str()),
                            _ => None,
                        })
                        .collect();
                    ChatMessage::new(role, text)
                } else {
                    ChatMessage::with_parts(role, out)
                },
            )
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    Ok((messages, sources))
}

/// Most bytes of undecoded media (images, videos, audio files) that waiting
/// requests may hold, with the downloads and the bodies of more than
/// [`MAX_JSON_BYTES`] being received, for the whole server: ten audio files
/// of the largest size, or four chat requests.
const MAX_WAITING_MEDIA_BYTES: usize = 256 << 20;

/// Most requests that download media at once, for the whole server: each
/// keeps a thread of the runtime's blocking pool (512), which the decoding of
/// `data:` URLs needs too.
const MAX_DOWNLOADS: usize = 64;

/// Most time the downloads of one request may take together: they hold room
/// that other requests wait for.
const DOWNLOAD_TIME_LIMIT: Duration = Duration::from_secs(120);

/// Opens a media URL, to be read within a time limit.
type OpenUrl = dyn Fn(&str, Duration) -> Result<Box<dyn Read + Send>, String> + Send + Sync;

fn bad_media(e: impl std::fmt::Display) -> ApiError {
    ApiError::bad_request(e.to_string(), Some("messages"))
}

fn too_much_media() -> ApiError {
    bad_media(format!(
        "the images and videos of the request hold more than {} MiB",
        crate::media::MAX_MEDIA_BYTES >> 20
    ))
}

/// The files behind `sources`, whose URLs `room` holds, and then the files.
/// Blocks while it downloads.
fn media_files(
    sources: Vec<MediaSource>,
    open_url: &OpenUrl,
    room: &mut OwnedSemaphorePermit,
) -> Result<Vec<MediaFile>, ApiError> {
    // The files the request holds come first: what is wrong with them is
    // told without waiting for a download, and none is held twice.
    let mut files = Vec::with_capacity(sources.len());
    let mut held = 0;
    for source in sources {
        files.push(if crate::media::is_remote_url(source.url()) {
            Err(source)
        } else {
            let bytes = crate::media::data_url_bytes(source.url()).map_err(bad_media)?;
            held += bytes.len();
            if held > crate::media::MAX_MEDIA_BYTES as usize {
                return Err(too_much_media());
            }
            Ok(source.file(bytes).map_err(bad_media)?)
        });
    }
    resize_room(room, held)?;
    let deadline = Instant::now() + DOWNLOAD_TIME_LIMIT;
    files
        .into_iter()
        .map(|file| match file {
            Ok(file) => Ok(file),
            Err(source) => {
                let left = deadline.saturating_duration_since(Instant::now());
                let body = open_url(source.url(), left).map_err(bad_media)?;
                let bytes = download(body, held, room)?;
                held += bytes.len();
                source.file(bytes).map_err(bad_media)
            }
        })
        .collect()
}

/// Reads `body` into memory, taking `room` before memory: it holds the
/// `held` bytes of the request's other files, and then this one's too.
fn download(
    mut body: impl Read,
    held: usize,
    room: &mut OwnedSemaphorePermit,
) -> Result<Vec<u8>, ApiError> {
    let max = (crate::media::MAX_MEDIA_BYTES as usize).saturating_sub(held);
    let mut data = Vec::new();
    let mut chunk = vec![0; 64 << 10];
    loop {
        let read = body.read(&mut chunk).map_err(bad_media)?;
        if read == 0 {
            break;
        }
        let size = data.len() + read;
        if size > max {
            return Err(too_much_media());
        }
        if size > data.capacity() {
            let capacity = (2 * data.capacity()).clamp(size, max);
            // Without room to grow ahead, the file may still fit.
            let capacity = match resize_room(room, held + capacity) {
                Ok(()) => capacity,
                Err(_) => {
                    resize_room(room, held + size)?;
                    size
                }
            };
            data.reserve_exact(capacity - data.len());
        }
        data.extend_from_slice(&chunk[..read]);
    }
    data.shrink_to_fit();
    resize_room(room, held + data.len())?;
    Ok(data)
}

/// Decodes the images and videos of a request (off the model's thread:
/// decoding blocks).
async fn decode_media(files: Vec<MediaFile>) -> Result<Vec<Media>, ApiError> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    tokio::task::spawn_blocking(move || {
        files
            .iter()
            .map(|file| match file {
                MediaFile::Image(bytes) => webslm_core::Image::decode(bytes)
                    .map(Media::Image)
                    .map_err(bad_media),
                MediaFile::Video(bytes) => crate::media::video_from_bytes(
                    bytes,
                    crate::media::DEFAULT_VIDEO_FPS,
                    crate::media::DEFAULT_MAX_FRAMES,
                )
                .map(Media::Video)
                .map_err(bad_media),
            })
            .collect()
    })
    .await
    .map_err(ApiError::internal)?
}

impl Common {
    /// Per-token log-probabilities requested: chat completions take
    /// `logprobs: true` and `top_logprobs: 0..=20`, completions
    /// `logprobs: 0..=20` (the number of alternatives).
    fn logprobs(&self, kind: Kind) -> Result<Option<usize>, ApiError> {
        const MAX_TOP: usize = 20;
        let top = match (kind, &self.logprobs) {
            (_, None | Some(Value::Null)) | (Kind::Chat, Some(Value::Bool(false))) => {
                if self.top_logprobs.is_some_and(|n| n > 0) {
                    return Err(ApiError::bad_request(
                        "`top_logprobs` needs `logprobs: true`",
                        Some("top_logprobs"),
                    ));
                }
                return Ok(None);
            }
            (Kind::Chat, Some(Value::Bool(true))) => self.top_logprobs.unwrap_or(0),
            (Kind::Completion, Some(v)) if v.as_u64().is_some() => {
                v.as_u64().unwrap_or_default() as usize
            }
            (Kind::Chat, _) => {
                return Err(ApiError::bad_request(
                    "`logprobs` must be a boolean",
                    Some("logprobs"),
                ));
            }
            (Kind::Completion, _) => {
                return Err(ApiError::bad_request(
                    "`logprobs` must be an integer (the number of alternatives)",
                    Some("logprobs"),
                ));
            }
        };
        if top > MAX_TOP {
            let param = if kind == Kind::Chat {
                "top_logprobs"
            } else {
                "logprobs"
            };
            return Err(ApiError::bad_request(
                format!("at most {MAX_TOP} alternatives per token are supported"),
                Some(param),
            ));
        }
        Ok(Some(top))
    }

    /// The JSON grammar of `response_format`, if any.
    fn json_grammar(&self) -> Result<Option<Arc<JsonGrammar>>, ApiError> {
        let Some(format) = &self.response_format else {
            return Ok(None);
        };
        let bad = |message: String| ApiError::bad_request(message, Some("response_format"));
        match format.get("type").and_then(Value::as_str) {
            Some("text") => Ok(None),
            Some("json_object") => Ok(Some(Arc::new(JsonGrammar::any_object()))),
            Some("json_schema") => {
                let schema = format
                    .get("json_schema")
                    .and_then(|s| s.get("schema"))
                    .ok_or_else(|| {
                        bad("`response_format.json_schema.schema` is required".to_owned())
                    })?;
                let grammar = JsonGrammar::from_schema(schema).map_err(|e| bad(e.to_string()))?;
                Ok(Some(Arc::new(grammar)))
            }
            Some(other) => Err(bad(format!(
                "unsupported response_format type `{other}` (use text, json_object or json_schema)"
            ))),
            None => Err(bad("`response_format.type` is required".to_owned())),
        }
    }

    /// Checks the fields and builds the generation options on top of the
    /// checkpoint's defaults.
    fn options(&self, kind: Kind, defaults: &SamplingParams) -> Result<GenerateOptions, ApiError> {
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
        let logprobs = self.logprobs(kind)?;
        let json = self.json_grammar()?;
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
        for (value, param, slot) in [
            (
                self.presence_penalty,
                "presence_penalty",
                &mut sampling.presence_penalty,
            ),
            (
                self.frequency_penalty,
                "frequency_penalty",
                &mut sampling.frequency_penalty,
            ),
        ] {
            if let Some(v) = value {
                if !(-2.0..=2.0).contains(&v) {
                    return Err(ApiError::bad_request(
                        format!("{param} must be between -2 and 2"),
                        Some(param),
                    ));
                }
                *slot = v;
            }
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
            stop_tokens: self.stop_token_ids.clone().unwrap_or_default(),
            template_kwargs: self.chat_template_kwargs.clone().unwrap_or_default(),
            ignore_stop_tokens: false,
            logprobs,
            json,
            thinking_budget: self.thinking_budget.map(ThinkingBudget::new),
            loop_detection: self
                .loop_detection
                .unwrap_or(false)
                .then(LoopDetection::default),
            context_shift: None,
            speculative: match &self.speculative {
                None => Speculative::Off,
                Some(value) => Speculative::from_json(value)
                    .map_err(|e| ApiError::bad_request(e, Some("speculative")))?,
            },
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
    /// Text-to-image models.
    images: Vec<images::ImageHandle>,
    api_key: Option<String>,
    allow_media_urls: bool,
    /// Speculative decoding of requests that do not choose.
    speculative: Speculative,
    /// One permit per byte of undecoded media that may still wait.
    media_room: Arc<Semaphore>,
    upload_times: UploadTimes,
    /// One permit per request that may still download media.
    downloads: Arc<Semaphore>,
    /// Downloads media ([`crate::media::open_url`], but in tests).
    open_url: Arc<OpenUrl>,
}

impl AppState {
    /// Takes room for `bytes` of media until the request's turn comes.
    fn take_media_room(&self, bytes: usize) -> Result<OwnedSemaphorePermit, ApiError> {
        take_room(&self.media_room, bytes)
    }

    fn ids(&self) -> Vec<String> {
        self.models.iter().map(|m| m.id.clone()).collect()
    }

    /// The ids of the encoders served.
    fn encoder_ids(&self) -> Vec<String> {
        self.models
            .iter()
            .filter(|m| matches!(m.worker, Worker::Encoder { .. }))
            .map(|m| m.id.clone())
            .collect()
    }

    /// The model a request names: by exact id, case-insensitively, or by the
    /// name after the organization; the only model when none is given.
    fn find(&self, requested: Option<&str>) -> Result<&ModelHandle, ApiError> {
        let Some(name) = requested.filter(|n| !n.is_empty()) else {
            return match self.models.as_slice() {
                [only] => Ok(only),
                [] => Err(ApiError::bad_request(
                    "this server has no text model (its models generate images: POST /v1/images/generations)",
                    Some("model"),
                )),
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
            .ok_or_else(|| {
                if self.images.iter().any(|m| m.id.eq_ignore_ascii_case(name)) {
                    ApiError::bad_request(
                        format!("`{name}` is a text-to-image model: POST /v1/images/generations"),
                        Some("model"),
                    )
                } else {
                    ApiError::model_not_found(name, &self.ids())
                }
            })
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
        FinishReason::StopToken
        | FinishReason::StopString
        | FinishReason::Complete
        | FinishReason::Loop
        | FinishReason::Aborted => "stop",
        FinishReason::MaxTokens | FinishReason::ContextFull => "length",
    }
}

/// `{token, logprob, bytes}` of a chat completion.
fn chat_logprob(t: &TokenLogprob) -> Value {
    json!({"token": t.token, "logprob": t.logprob, "bytes": t.bytes})
}

/// `choices[].logprobs` of a chat completion (or chunk).
fn chat_logprobs(entries: &[Logprobs]) -> Value {
    let content: Vec<Value> = entries
        .iter()
        .map(|e| {
            let mut entry = chat_logprob(&e.chosen);
            entry["top_logprobs"] = e.top.iter().map(chat_logprob).collect();
            entry
        })
        .collect();
    json!({"content": content, "refusal": null})
}

/// `choices[].logprobs` of a legacy completion (or chunk).
fn completion_logprobs(entries: &[Logprobs]) -> Value {
    json!({
        "tokens": entries.iter().map(|e| e.chosen.token.clone()).collect::<Vec<_>>(),
        "token_logprobs": entries.iter().map(|e| e.chosen.logprob).collect::<Vec<_>>(),
        "top_logprobs": entries
            .iter()
            .map(|e| {
                e.top
                    .iter()
                    .map(|t| (t.token.clone(), json!(t.logprob)))
                    .collect::<Map<String, Value>>()
            })
            .collect::<Vec<_>>(),
        "text_offset": entries.iter().map(|e| e.text_offset).collect::<Vec<_>>(),
    })
}

/// Token counts of a generation.
#[derive(Debug, Clone, Copy)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    /// Tokens drafted by speculative decoding, and those confirmed.
    drafted_tokens: usize,
    accepted_tokens: usize,
    /// Prompt tokens not computed: reused from a pooled session or loaded
    /// from the prefix cache.
    cached_tokens: usize,
}

impl Usage {
    /// OpenAI's `usage`; speculative decoding reports its drafted tokens
    /// as `completion_tokens_details` (`accepted_prediction_tokens` and
    /// `rejected_prediction_tokens`, as for predicted outputs), and
    /// `prompt_tokens_details.cached_tokens` the prompt tokens not
    /// computed, as OpenAI reports prompt caching.
    fn to_json(self) -> Value {
        let mut usage = json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
        });
        if self.drafted_tokens > 0 {
            usage["completion_tokens_details"] = json!({
                "accepted_prediction_tokens": self.accepted_tokens,
                "rejected_prediction_tokens": self.drafted_tokens - self.accepted_tokens,
            });
        }
        usage
    }
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut data: Vec<Value> = state
        .models
        .iter()
        .map(|m| {
            let mut entry = json!({
                "id": m.id,
                "object": "model",
                "created": m.created,
                "owned_by": "webslm",
                "context_length": m.context_length,
                "device": m.device,
                "kv_cache": m.kv_cache,
            });
            if let Some(adapter) = &m.adapter {
                entry["adapter"] = adapter.clone();
            }
            if let Worker::Encoder { dimensions, .. } = &m.worker {
                entry["embedding"] = json!(true);
                entry["dimensions"] = json!(dimensions);
            }
            if let Worker::Speech(_) = &m.worker {
                entry["transcription"] = json!(true);
            }
            entry
        })
        .collect();
    data.extend(images::list_entries(&state.images));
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
    room: OwnedSemaphorePermit,
) -> Result<Response, ApiError> {
    let model = state.find(common.model.as_deref())?;
    let defaults = model.defaults.resolve(
        common.temperature,
        common.chat_template_kwargs.as_ref().unwrap_or(&Map::new()),
    );
    let mut options = common.options(kind, &defaults)?;
    if common.speculative.is_none() {
        options.speculative = state.speculative;
    }
    let want_logprobs = options.logprobs.is_some();
    let Worker::Language(jobs) = &model.worker else {
        return Err(ApiError::bad_request(
            format!(
                "`{}` is {}: use {}",
                model.id,
                model.worker.kind(),
                model.worker.route()
            ),
            Some("model"),
        ));
    };
    let max_tokens = match (kind, common.max_tokens()) {
        (_, Some(n)) => Some(n),
        // The legacy completions API defaults to 16 tokens.
        (Kind::Completion, None) => Some(16),
        (Kind::Chat, None) => None,
    };
    let (events_tx, mut events) = mpsc::unbounded_channel();
    jobs.send(Job {
        prompt,
        room,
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
        let mut entries = Vec::new();
        while let Some(event) = events.recv().await {
            match event {
                Event::Token {
                    text: delta,
                    logprobs,
                } => {
                    entries.extend(logprobs);
                    text.push_str(&delta);
                }
                Event::Done { finish, usage } => {
                    let mut body =
                        kind.response(&meta, &text, finish_reason(finish), usage.to_json());
                    if want_logprobs {
                        body["choices"][0]["logprobs"] = match kind {
                            Kind::Chat => chat_logprobs(&entries),
                            Kind::Completion => completion_logprobs(&entries),
                        };
                    }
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
                Event::Token { text, logprobs } => {
                    let mut chunk = s.kind.chunk(&s.meta, Some(&text), None, first);
                    if !logprobs.is_empty() {
                        chunk["choices"][0]["logprobs"] = match s.kind {
                            Kind::Chat => chat_logprobs(&logprobs),
                            Kind::Completion => completion_logprobs(&logprobs),
                        };
                    }
                    s.queue.push_back(chunk.to_string());
                }
                Event::Done { finish, usage } => {
                    let text = (first && s.kind == Kind::Chat).then_some("");
                    let mut chunk = s
                        .kind
                        .chunk(&s.meta, text, Some(finish_reason(finish)), first);
                    let usage = usage.to_json();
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

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: RequestBody<MAX_CHAT_BYTES>,
) -> Response {
    let result = async {
        let RequestBody { bytes, mut room } = body;
        let size = bytes.len();
        let request: ChatRequest = parse_json(&bytes)?;
        let (messages, sources) = chat_messages(request.messages, state.allow_media_urls)?;
        let media = sources.iter().map(|s| s.url().len()).sum();
        let rest = size.saturating_sub(media);
        if rest > MAX_JSON_BYTES && rest - escaped_slashes(&bytes) > MAX_JSON_BYTES {
            return Err(ApiError::too_large(
                "The request, its images and videos aside,",
                MAX_JSON_BYTES,
            ));
        }
        drop(bytes); // Not held while the request waits.
        // What is kept is counted before it waits for a thread.
        resize_room(&mut room, media)?;
        let files = if sources.is_empty() {
            Vec::new()
        } else {
            let remote = |s: &MediaSource| crate::media::is_remote_url(s.url());
            let slot = if sources.iter().any(remote) {
                let slot = Arc::clone(&state.downloads).try_acquire_owned();
                Some(slot.map_err(|_| ApiError::overloaded())?)
            } else {
                None
            };
            let open_url = Arc::clone(&state.open_url);
            let files;
            (files, room) = tokio::task::spawn_blocking(move || {
                let _slot = slot;
                let files = media_files(sources, &*open_url, &mut room)?;
                Ok::<_, ApiError>((files, room))
            })
            .await
            .map_err(ApiError::internal)??;
            files
        };
        respond(
            &state,
            Kind::Chat,
            request.common,
            Prompt::Chat(messages, files),
            room,
        )
        .await
    }
    .await;
    result.unwrap_or_else(IntoResponse::into_response)
}

async fn completions(
    State(state): State<Arc<AppState>>,
    body: RequestBody<MAX_JSON_BYTES>,
) -> Response {
    let result = async {
        let request: CompletionRequest = parse_json(&body.bytes)?;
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
            body.room,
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

/// `input` of an embeddings request: a string, strings, token ids, or
/// lists of token ids.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbeddingInputField {
    One(String),
    Many(Vec<String>),
    Tokens(Vec<u32>),
    ManyTokens(Vec<Vec<u32>>),
}

/// `POST /v1/embeddings`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingRequest {
    input: EmbeddingInputField,
    #[serde(default)]
    model: Option<String>,
    /// `"float"` (default) or `"base64"` (little-endian f32).
    #[serde(default)]
    encoding_format: Option<String>,
    /// Accepted when it is the model's own length.
    #[serde(default)]
    dimensions: Option<usize>,
    /// OpenAI's end-user id: accepted, unused.
    #[serde(default, rename = "user")]
    _user: Option<serde::de::IgnoredAny>,
}

/// Most inputs in one embeddings request (OpenAI's limit).
const MAX_EMBEDDING_INPUTS: usize = 2048;

impl EmbeddingRequest {
    /// The inputs, checked: none empty for texts, at most
    /// [`MAX_EMBEDDING_INPUTS`].
    fn input(self) -> Result<EmbedInput, ApiError> {
        let input = match self.input {
            EmbeddingInputField::One(text) => EmbedInput::Texts(vec![text]),
            EmbeddingInputField::Many(texts) => EmbedInput::Texts(texts),
            EmbeddingInputField::Tokens(ids) => EmbedInput::Tokens(vec![ids]),
            EmbeddingInputField::ManyTokens(ids) => EmbedInput::Tokens(ids),
        };
        let count = match &input {
            EmbedInput::Texts(texts) => texts.len(),
            EmbedInput::Tokens(ids) => ids.len(),
        };
        if count == 0 || count > MAX_EMBEDDING_INPUTS {
            return Err(ApiError::bad_request(
                format!("`input` must hold 1 to {MAX_EMBEDDING_INPUTS} entries, got {count}"),
                Some("input"),
            ));
        }
        if let EmbedInput::Tokens(ids) = &input
            && ids.iter().any(Vec::is_empty)
        {
            return Err(ApiError::bad_request(
                "a token-id input is empty",
                Some("input"),
            ));
        }
        Ok(input)
    }
}

/// Little-endian f32 values in base64, as OpenAI's `encoding_format:
/// "base64"`.
fn base64_floats(values: &[f32]) -> String {
    use base64::Engine as _;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `/v1/embeddings`: the embeddings of an encoder, in OpenAI's shape.
async fn embeddings(
    State(state): State<Arc<AppState>>,
    body: RequestBody<MAX_JSON_BYTES>,
) -> Response {
    let result = async {
        let mut request: EmbeddingRequest = parse_json(&body.bytes)?;
        let base64 = match request.encoding_format.take().as_deref() {
            None | Some("float") => false,
            Some("base64") => true,
            Some(other) => {
                return Err(ApiError::bad_request(
                    format!("`encoding_format` `{other}`: expected float or base64"),
                    Some("encoding_format"),
                ));
            }
        };
        let model = state.find(request.model.as_deref())?;
        let Worker::Encoder { jobs, dimensions } = &model.worker else {
            return Err(ApiError::bad_request(
                format!(
                    "`{}` is not an embedding model; this server embeds with: {}",
                    model.id,
                    state.encoder_ids().join(", ")
                ),
                Some("model"),
            ));
        };
        if let Some(asked) = request.dimensions
            && asked != *dimensions
        {
            return Err(ApiError::bad_request(
                format!("`dimensions` {asked}: this model's embeddings have {dimensions}"),
                Some("dimensions"),
            ));
        }
        let input = request.input()?;
        let (reply, answer) = oneshot::channel();
        jobs.send(EmbedJob { input, reply })
            .map_err(|_| ApiError::internal("the model thread has stopped"))?;
        let embeddings = answer
            .await
            .map_err(|_| ApiError::internal("the model thread has stopped"))??;
        let data: Vec<Value> = embeddings
            .vectors()
            .enumerate()
            .map(|(index, vector)| {
                let embedding = if base64 {
                    json!(base64_floats(vector))
                } else {
                    json!(vector)
                };
                json!({"object": "embedding", "index": index, "embedding": embedding})
            })
            .collect();
        let tokens: usize = embeddings.tokens.iter().sum();
        Ok(Json(json!({
            "object": "list",
            "data": data,
            "model": model.id,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }))
        .into_response())
    }
    .await;
    result.unwrap_or_else(IntoResponse::into_response)
}

/// One part of a `multipart/form-data` body.
#[derive(Debug, PartialEq)]
struct FormPart {
    name: String,
    filename: Option<String>,
    data: Vec<u8>,
}

/// The boundary of a `multipart/form-data` content type.
fn multipart_boundary(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(header::CONTENT_TYPE)?.to_str().ok()?;
    let (kind, params) = value.split_once(';')?;
    if !kind.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    params.split(';').find_map(|p| {
        let (key, value) = p.trim().split_once('=')?;
        key.trim()
            .eq_ignore_ascii_case("boundary")
            .then(|| value.trim().trim_matches('"').to_owned())
    })
}

/// The value of `key="..."` in a `Content-Disposition` header.
fn disposition_param(header: &str, key: &str) -> Option<String> {
    header.split(';').find_map(|p| {
        let (k, v) = p.trim().split_once('=')?;
        k.trim()
            .eq_ignore_ascii_case(key)
            .then(|| v.trim().trim_matches('"').to_owned())
    })
}

/// The parts of a `multipart/form-data` body (RFC 7578).
fn parse_multipart(body: &[u8], boundary: &str) -> Result<Vec<FormPart>, String> {
    let delimiter = format!("--{boundary}");
    let find = |haystack: &[u8], needle: &[u8], from: usize| -> Option<usize> {
        haystack
            .get(from..)?
            .windows(needle.len())
            .position(|w| w == needle)
            .map(|i| i + from)
    };
    let mut at = find(body, delimiter.as_bytes(), 0).ok_or("no multipart boundary in the body")?;
    let mut parts = Vec::new();
    loop {
        at += delimiter.len();
        if body.get(at..at + 2) == Some(b"--") {
            return Ok(parts);
        }
        // The line break after the boundary.
        at = find(body, b"\r\n", at).ok_or("truncated multipart body")? + 2;
        let headers_end = find(body, b"\r\n\r\n", at).ok_or("truncated multipart headers")?;
        let headers = String::from_utf8_lossy(&body[at..headers_end]);
        let content = headers_end + 4;
        let next = find(body, format!("\r\n{delimiter}").as_bytes(), content)
            .ok_or("unterminated multipart part")?;
        let disposition = headers
            .split("\r\n")
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-disposition")
                    .then_some(value)
            })
            .ok_or("a multipart part without Content-Disposition")?;
        parts.push(FormPart {
            name: disposition_param(disposition, "name").unwrap_or_default(),
            filename: disposition_param(disposition, "filename"),
            data: body[content..next].to_vec(),
        });
        at = next + 2;
    }
}

/// `response_format` of the audio routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

impl AudioFormat {
    fn parse(s: &str) -> Result<Self, ApiError> {
        match s {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "verbose_json" => Ok(Self::VerboseJson),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            other => Err(ApiError::bad_request(
                format!(
                    "`response_format` `{other}`: expected json, text, verbose_json, srt or vtt"
                ),
                Some("response_format"),
            )),
        }
    }
}

/// `seconds` as a subtitle timestamp, `hh:mm:ss,mmm` (`.` before the
/// milliseconds for WebVTT).
fn subtitle_time(seconds: f64, separator: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// A transcription in the `response_format` asked for.
fn audio_response(result: &Transcription, task: Task, format: AudioFormat) -> Response {
    let text_response =
        |body: String, mime: &'static str| ([(header::CONTENT_TYPE, mime)], body).into_response();
    let segments = result.segments.iter().filter(|s| !s.text.trim().is_empty());
    match format {
        AudioFormat::Json => Json(json!({
            "text": result.text,
            "usage": {"type": "duration", "seconds": result.duration.ceil() as u64},
        }))
        .into_response(),
        AudioFormat::Text => {
            text_response(format!("{}\n", result.text), "text/plain; charset=utf-8")
        }
        AudioFormat::VerboseJson => {
            let segments: Vec<Value> = result
                .segments
                .iter()
                .enumerate()
                .map(|(id, s)| {
                    json!({
                        "id": id, "seek": (s.start * 100.0).round() as u64,
                        "start": s.start, "end": s.end, "text": s.text, "tokens": s.tokens,
                        "temperature": 0.0,
                    })
                })
                .collect();
            let language = result
                .language
                .as_deref()
                .map(|code| webslm_models::speech::language_name(code).unwrap_or(code))
                .unwrap_or("english");
            Json(json!({
                "task": task.as_str(),
                "language": language,
                "duration": result.duration,
                "text": result.text,
                "segments": segments,
                "usage": {"type": "duration", "seconds": result.duration.ceil() as u64},
            }))
            .into_response()
        }
        AudioFormat::Srt => {
            let body: String = segments
                .enumerate()
                .map(|(i, s)| {
                    format!(
                        "{}\n{} --> {}\n{}\n\n",
                        i + 1,
                        subtitle_time(s.start, ','),
                        subtitle_time(s.end, ','),
                        s.text.trim()
                    )
                })
                .collect();
            text_response(body, "application/x-subrip; charset=utf-8")
        }
        AudioFormat::Vtt => {
            let body: String = segments
                .map(|s| {
                    format!(
                        "{} --> {}\n{}\n\n",
                        subtitle_time(s.start, '.'),
                        subtitle_time(s.end, '.'),
                        s.text.trim()
                    )
                })
                .collect();
            text_response(format!("WEBVTT\n\n{body}"), "text/vtt; charset=utf-8")
        }
    }
}

type AudioBody = RequestBody<{ crate::media::MAX_AUDIO_BYTES }>;

/// `/v1/audio/transcriptions`.
async fn transcriptions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: AudioBody,
) -> Response {
    audio_route(&state, &headers, body, Task::Transcribe)
        .await
        .unwrap_or_else(IntoResponse::into_response)
}

/// `/v1/audio/translations`: speech in any language to English text.
async fn translations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: AudioBody,
) -> Response {
    audio_route(&state, &headers, body, Task::Translate)
        .await
        .unwrap_or_else(IntoResponse::into_response)
}

/// Reads OpenAI's multipart form (`file`, `model`, `language`,
/// `response_format`; `prompt` and `temperature` are accepted and
/// ignored), runs the speech model and shapes its answer.
async fn audio_route(
    state: &AppState,
    headers: &HeaderMap,
    body: AudioBody,
    task: Task,
) -> Result<Response, ApiError> {
    let boundary = multipart_boundary(headers).ok_or_else(|| {
        ApiError::bad_request(
            "Expected a multipart/form-data body with a `file` field",
            Some("file"),
        )
    })?;
    let RequestBody { bytes, mut room } = body;
    let mut parts = parse_multipart(&bytes, &boundary)
        .map_err(|e| ApiError::bad_request(format!("Invalid multipart body: {e}"), None))?;
    drop(bytes); // Not held while the request waits.
    let file = parts
        .iter()
        .position(|p| p.name == "file")
        .map(|i| parts.remove(i))
        .ok_or_else(|| ApiError::bad_request("`file` is required", Some("file")))?;
    let field = |name: &str| {
        parts
            .iter()
            .find(|p| p.name == name)
            .map(|p| String::from_utf8_lossy(&p.data).trim().to_owned())
            .filter(|v| !v.is_empty())
    };
    let format = AudioFormat::parse(field("response_format").as_deref().unwrap_or("json"))?;
    let model = state.find(field("model").as_deref())?;
    let Worker::Speech(jobs) = &model.worker else {
        return Err(ApiError::bad_request(
            format!(
                "`{}` is {}, not a speech recognition model: use {}",
                model.id,
                model.worker.kind(),
                model.worker.route()
            ),
            Some("model"),
        ));
    };
    resize_room(&mut room, file.data.len())?;
    let options = TranscribeOptions {
        language: field("language"),
        task,
        max_new_tokens: None,
    };
    drop(parts);
    let (reply, answer) = oneshot::channel();
    jobs.send(TranscribeJob {
        data: file.data,
        name: file.filename.unwrap_or_else(|| "file".to_owned()),
        room,
        options,
        reply,
    })
    .map_err(|_| ApiError::internal("the model thread has stopped"))?;
    let result = answer
        .await
        .map_err(|_| ApiError::internal("the model thread has stopped"))??;
    Ok(audio_response(&result, task, format))
}

async fn not_found() -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        message: "Unknown route; this server implements /v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/images/generations, /v1/audio/transcriptions, /v1/audio/translations and /health".to_owned(),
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
        .route("/embeddings", post(embeddings))
        .route("/images/generations", post(images::generations))
        .route("/audio/transcriptions", post(transcriptions))
        .route("/audio/translations", post(translations))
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
    let mut image_models = Vec::new();
    for spec in models {
        let opts = options.clone();
        if webslm_native::image::is_image_pipeline(&spec.dir) {
            let handle = tokio::task::spawn_blocking(move || {
                images::spawn_image_model(spec, &opts).map_err(|e| e.to_string())
            })
            .await?
            .map_err(CliError::from)?;
            image_models.push(handle);
            continue;
        }
        let handle = tokio::task::spawn_blocking(move || {
            spawn_model(spec, &opts).map_err(|e| e.to_string())
        })
        .await?
        .map_err(CliError::from)?;
        served.push(handle);
    }
    let devices = served
        .iter()
        .map(|m| (m.id.clone(), m.device.clone()))
        .chain(
            image_models
                .iter()
                .map(|m| (m.id.clone(), m.device.clone())),
        )
        .collect();
    let state = Arc::new(AppState {
        models: served,
        images: image_models,
        api_key: options.api_key.clone().filter(|k| !k.is_empty()),
        allow_media_urls: options.allow_media_urls,
        speculative: options.speculative,
        media_room: Arc::new(Semaphore::new(MAX_WAITING_MEDIA_BYTES)),
        upload_times: UploadTimes::default(),
        downloads: Arc::new(Semaphore::new(MAX_DOWNLOADS)),
        open_url: Arc::new(crate::media::open_url),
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
        devices,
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
        .map(|a| locate_adapter(a, args.adapter_scale, args.adapter_mode))
        .transpose()?;
    let mut specs = Vec::new();
    for repo in &args.repos {
        let located = locate(repo)?;
        if specs.iter().any(|s: &ModelSpec| s.id == located.id) {
            return Err(format!("{} is listed twice", located.id).into());
        }
        let quantized_dir = located.quantized_root();
        specs.push(ModelSpec {
            id: located.id,
            dir: located.dir,
            adapter: adapter.clone(),
            quantized_dir,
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
        activations: args.activations,
        max_concurrent: args.max_concurrent as usize,
        context_length: args.ctx,
        kv_cache: args.kv.kv_cache(),
        kv_eviction: args.kv.kv_eviction(),
        cors: args.cors,
        device: args.device,
        allow_media_urls: args.allow_media_urls,
        speculative: args.speculative,
        prefix_cache: args
            .prefix
            .store(PrefixCacheMode::Memory, true)?
            .map(|spec| webslm_native::prefix::SharedStore::open(&spec)),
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
            "loading {} ({}, device {:?}, {} CPU threads{with_adapter})",
            ids.join(", "),
            options.weight_format,
            options.device,
            webslm_cpu::num_threads()
        );
        let auth = options.api_key.is_some();
        let server = start(specs, options, shutdown_signal()).await?;
        for model in server.models() {
            eprintln!("{}: {}", model.0, model.1);
        }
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
    fn parses_multipart_forms() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "multipart/form-data; boundary=\"XyZ\"".parse().unwrap(),
        );
        assert_eq!(multipart_boundary(&headers).as_deref(), Some("XyZ"));
        let body =
            b"preamble\r\n--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n\
--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
Content-Type: audio/wav\r\n\r\nRI\r\nFF\r\n--XyZ--\r\n";
        let parts = parse_multipart(body, "XyZ").unwrap();
        assert_eq!(
            parts,
            vec![
                FormPart {
                    name: "model".to_owned(),
                    filename: None,
                    data: b"m".to_vec()
                },
                FormPart {
                    name: "file".to_owned(),
                    filename: Some("a.wav".to_owned()),
                    data: b"RI\r\nFF".to_vec()
                },
            ]
        );
        assert!(
            parse_multipart(
                b"--XyZ\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nx",
                "XyZ"
            )
            .is_err()
        );
        assert!(parse_multipart(b"no boundary", "XyZ").is_err());
        headers.insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        assert_eq!(multipart_boundary(&headers), None);
    }

    /// A state with one model whose jobs pile up in `worker`'s channel, and
    /// room for `media_room` bytes of waiting media.
    fn waiting_state(worker: Worker, media_room: usize) -> State<Arc<AppState>> {
        State(Arc::new(AppState {
            models: vec![ModelHandle {
                id: "m".to_owned(),
                created: 0,
                context_length: 64,
                defaults: CheckpointSampling::new(None, "llama", &GenerationConfig::default()),
                adapter: None,
                device: "cpu".to_owned(),
                kv_cache: Value::Null,
                worker,
            }],
            images: Vec::new(),
            api_key: None,
            allow_media_urls: false,
            speculative: Speculative::Off,
            media_room: Arc::new(Semaphore::new(media_room)),
            upload_times: UploadTimes::default(),
            downloads: Arc::new(Semaphore::new(MAX_DOWNLOADS)),
            open_url: Arc::new(|_, _| Err("no download in this test".to_owned())),
        }))
    }

    /// Fails with the answer when `request` ends instead of waiting.
    async fn assert_waits(request: &mut tokio::task::JoinHandle<Response>) {
        let wait = std::time::Duration::from_millis(200);
        assert!(tokio::time::timeout(wait, request).await.is_err());
    }

    async fn assert_overloaded(request: tokio::task::JoinHandle<Response>) {
        let wait = std::time::Duration::from_secs(5);
        let response = tokio::time::timeout(wait, request)
            .await
            .expect("the request waits instead of being refused")
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let error: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["type"], "server_error");
        assert_eq!(error["error"]["code"], "server_overloaded");
    }

    #[tokio::test]
    async fn waiting_audio_is_bounded_and_not_decoded() {
        let (jobs, mut waiting) = mpsc::unbounded_channel();
        // A silent 8-bit WAV file of 1000 samples.
        let mut wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(b"\x01\0\x08\0data\xe8\x03\0\0");
        wav.resize(wav.len() + 1000, 128);
        let state = waiting_state(Worker::Speech(jobs), 2 * wav.len());
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "multipart/form-data; boundary=XyZ".parse().unwrap(),
        );
        let mut body =
            b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n"
                .to_vec();
        body.extend_from_slice(&wav);
        body.extend_from_slice(b"\r\n--XyZ--\r\n");
        let body = Bytes::from(body);
        let request = || {
            let bytes = body.clone();
            let room = state.take_media_room(0).unwrap();
            let body = RequestBody { bytes, room };
            tokio::spawn(transcriptions(state.clone(), headers.clone(), body))
        };
        let (mut first, mut second) = (request(), request());
        assert_waits(&mut first).await;
        assert_waits(&mut second).await;
        assert_overloaded(request()).await;
        // Taking a request out of the queue makes room for another.
        assert_eq!(waiting.recv().await.unwrap().data, wav);
        assert_waits(&mut request()).await;
        assert_overloaded(request()).await;
    }

    #[tokio::test]
    async fn waiting_images_are_bounded_and_checked_first() {
        let (jobs, mut waiting) = mpsc::unbounded_channel();
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(64, 64)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let data_url = |bytes: &[u8]| {
            use base64::Engine as _;
            let data = base64::engine::general_purpose::STANDARD.encode(bytes);
            format!("data:image/png;base64,{data}")
        };
        let url = data_url(png.get_ref());
        let state = waiting_state(Worker::Language(jobs), url.len());
        let request = |url: Option<&str>| {
            let content = match url {
                Some(url) => json!([{"type": "image_url", "image_url": {"url": url}}]),
                None => json!("Hi"),
            };
            let body = json!({"messages": [{"role": "user", "content": content}]});
            let body = RequestBody {
                bytes: body.to_string().into(),
                room: state.take_media_room(0).unwrap(),
            };
            tokio::spawn(chat_completions(state.clone(), body))
        };
        assert_waits(&mut request(Some(&url))).await;
        assert_overloaded(request(Some(&url))).await;
        // Requests without media are not concerned.
        assert_waits(&mut request(None)).await;
        // What is wrong with the media itself is told without waiting.
        for bad in [
            "data:image/png;base64,%",
            "ftp://a/b.png",
            &data_url(b"not an image"),
        ] {
            let wait = std::time::Duration::from_secs(5);
            let response = tokio::time::timeout(wait, request(Some(bad))).await;
            let response = response.expect("waits").unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{bad}");
        }
        let job = waiting.recv().await.unwrap();
        let Prompt::Chat(_, files) = &job.prompt else {
            panic!("not a chat");
        };
        assert_eq!(*files, [MediaFile::Image(png.get_ref().clone())]);
        drop(job);
        assert_waits(&mut request(Some(&url))).await;
    }

    /// Serves `state` on a free port and returns its base URL.
    async fn serve_state(state: State<Arc<AppState>>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, router(state.0, false)).await });
        format!("http://{addr}/v1")
    }

    /// The status, `type` and `code` of an answer in the OpenAI error shape.
    async fn error_of(response: reqwest::Response) -> (u16, String, String) {
        let status = response.status().as_u16();
        let body = response.text().await.unwrap();
        let error: Value = serde_json::from_str(&body).unwrap_or_else(|_| panic!("{body}"));
        let field = |name: &str| error["error"][name].as_str().unwrap().to_owned();
        (status, field("type"), field("code"))
    }

    /// A chat body with a PNG file of `size` bytes (padded after its end).
    fn chat_with_image(size: usize) -> String {
        use base64::Engine as _;
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(4, 4)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let mut png = png.into_inner();
        png.resize(size, 0);
        let data = base64::engine::general_purpose::STANDARD.encode(png);
        let url = format!("data:image/png;base64,{data}");
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}]}]})
        .to_string()
    }

    /// Asks for a chat about the video behind `url`.
    fn chat_with_video(
        state: &State<Arc<AppState>>,
        url: &str,
    ) -> tokio::task::JoinHandle<Response> {
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": url}}]}]});
        let body = RequestBody {
            bytes: body.to_string().into(),
            room: state.take_media_room(0).unwrap(),
        };
        tokio::spawn(chat_completions(state.clone(), body))
    }

    /// [`waiting_state`] with media URLs that `open_url` answers.
    fn downloading_state(
        worker: Worker,
        media_room: usize,
        open_url: impl Fn(&str) -> Result<Box<dyn Read + Send>, String> + Send + Sync + 'static,
    ) -> State<Arc<AppState>> {
        let mut state = waiting_state(worker, media_room);
        let app = Arc::get_mut(&mut state.0).unwrap();
        app.allow_media_urls = true;
        app.open_url = Arc::new(move |url, _| open_url(url));
        state
    }

    #[tokio::test]
    async fn a_hanging_download_does_not_hold_other_requests() {
        let (jobs, mut waiting) = mpsc::unbounded_channel::<Job>();
        // Stands for the model: takes the requests in turn.
        tokio::spawn(async move {
            while let Some(mut job) = waiting.recv().await {
                if let Prompt::Chat(_, files) = &mut job.prompt {
                    let _ = decode_media(std::mem::take(files)).await;
                }
                let _ = job.events.send(Event::Done {
                    finish: FinishReason::MaxTokens,
                    usage: Usage {
                        prompt_tokens: 1,
                        completion_tokens: 0,
                        drafted_tokens: 0,
                        accepted_tokens: 0,
                        cached_tokens: 0,
                    },
                });
            }
        });
        let (hang_up, hanging) = std::sync::mpsc::channel::<()>();
        let hanging = std::sync::Mutex::new(hanging);
        let state = downloading_state(Worker::Language(jobs), 1000, move |_| {
            let _ = hanging.lock().unwrap().recv();
            Err("the host hung up".to_owned())
        });
        let mut slow = chat_with_video(&state, "http://example.com/v.mp4");
        assert_waits(&mut slow).await;
        let other = RequestBody {
            bytes: r#"{"messages": [{"role": "user", "content": "Hi"}]}"#.into(),
            room: state.take_media_room(0).unwrap(),
        };
        let wait = Duration::from_secs(5);
        let answer = tokio::time::timeout(wait, chat_completions(state.clone(), other)).await;
        assert_eq!(answer.expect("held").status(), StatusCode::OK);
        drop(hang_up);
        assert_eq!(slow.await.unwrap().status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn downloads_share_the_room_of_waiting_media() {
        /// 600 KiB, then what comes after `more` hangs up.
        struct Body(
            std::io::Take<std::io::Repeat>,
            std::sync::mpsc::Receiver<()>,
        );
        impl Read for Body {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                let read = self.0.read(out)?;
                if read == 0 {
                    let _ = self.1.recv();
                }
                Ok(read)
            }
        }
        const SIZE: usize = 600 << 10;
        const ROOM: usize = 2 * SIZE;
        let (jobs, mut waiting) = mpsc::unbounded_channel();
        let bodies = std::sync::Mutex::new(Vec::new());
        let mut ends = Vec::new();
        for _ in 0..3 {
            let (end, ended) = std::sync::mpsc::channel();
            ends.push(end);
            let body = Body(std::io::repeat(1).take(SIZE as u64), ended);
            bodies.lock().unwrap().push(body);
        }
        let state = downloading_state(Worker::Language(jobs), ROOM, move |_| {
            // The last end belongs to the first body taken.
            Ok(Box::new(bodies.lock().unwrap().pop().unwrap()))
        });
        let url = "https://example.com/v.mp4";
        let mut first = chat_with_video(&state, url);
        assert_waits(&mut first).await;
        assert!(state.media_room.available_permits() <= ROOM - SIZE);
        assert_overloaded(chat_with_video(&state, url)).await;
        // Once its size is known, a file only keeps the room it needs.
        ends.pop();
        let job = waiting.recv().await.unwrap();
        assert_eq!(state.media_room.available_permits(), ROOM - SIZE);
        drop(job);
        assert_eq!(state.media_room.available_permits(), ROOM);
        assert_eq!(first.await.unwrap().status(), 500);
    }

    #[tokio::test]
    async fn uploads_that_stall_are_cut() {
        const ROOM: usize = 32 << 20;
        let (jobs, mut waiting) = mpsc::unbounded_channel();
        let mut state = waiting_state(Worker::Language(jobs), ROOM);
        Arc::get_mut(&mut state.0).unwrap().upload_times = UploadTimes {
            idle: Duration::from_secs(1),
            total: Duration::from_secs(4),
            refused: Duration::from_millis(500),
        };
        let base = serve_state(state.clone()).await;
        let client = reqwest::Client::new();
        // Declares `size` bytes, then sends `chunks`, one every 150 ms.
        let upload = |route: &str, size: usize, chunks: Vec<Vec<u8>>| {
            let chunks = stream::iter(chunks).then(|chunk| async {
                tokio::time::sleep(Duration::from_millis(150)).await;
                Ok::<_, std::io::Error>(chunk)
            });
            let request = client
                .post(format!("{base}{route}"))
                .header(header::CONTENT_LENGTH, size)
                .body(reqwest::Body::wrap_stream(chunks.chain(stream::pending())))
                .send();
            async {
                let answer = tokio::time::timeout(Duration::from_secs(10), request).await;
                error_of(answer.expect("still waiting for the body").unwrap()).await
            }
        };
        let kind = "invalid_request_error".to_owned();
        let timeout = (408, kind.clone(), "request_timeout".to_owned());
        let stalled = upload("/chat/completions", 4 << 20, Vec::new());
        let trickling = upload("/chat/completions", 4 << 20, vec![vec![b' ']; 60]);
        let refused = upload("/completions", 4 << 20, Vec::new());
        // Slow, but it keeps coming for longer than `idle`.
        let body = chat_with_image(3 << 20).into_bytes();
        let chunks = body.chunks(body.len() / 10).map(<[u8]>::to_vec).collect();
        let slow = tokio::spawn(upload("/chat/completions", body.len(), chunks));
        let (stalled, trickling, refused) = tokio::join!(stalled, trickling, refused);
        assert_eq!(stalled, timeout);
        assert_eq!(trickling, timeout);
        assert_eq!(refused, (413, kind, "request_too_large".to_owned()));
        assert!(!slow.is_finished());
        drop(waiting.try_recv().unwrap());
        assert_eq!(state.media_room.available_permits(), ROOM);
    }

    /// Counts the bytes each thread holds.
    struct CountingAllocator;

    thread_local! {
        static ALLOCATED: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
    }

    fn count(bytes: isize) {
        let _ = ALLOCATED.try_with(|n| n.set(n.get() + bytes));
    }

    // SAFETY: every call goes to the system's allocator unchanged.
    unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
            count(layout.size() as isize);
            // SAFETY: the caller keeps `alloc`'s contract.
            unsafe { std::alloc::System.alloc(layout) }
        }

        unsafe fn dealloc(&self, at: *mut u8, layout: std::alloc::Layout) {
            count(-(layout.size() as isize));
            // SAFETY: `at` comes from `alloc` above, with this layout.
            unsafe { std::alloc::System.dealloc(at, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    /// An inline video of `size` bytes, as is in its `data:` URL.
    fn inline_video(size: usize) -> MediaSource {
        MediaSource::Video(format!("data:video/mp4,{}", "a".repeat(size)))
    }

    #[test]
    fn a_download_holds_no_more_than_its_room() {
        const SIZE: usize = 1 << 20;
        let before = ALLOCATED.get();
        let room = Arc::new(Semaphore::new(8 * SIZE));
        let sources = vec![
            inline_video(SIZE),
            MediaSource::Video("https://example.com/v.mp4".to_owned()),
        ];
        let mut taken = take_room(&room, 2 * SIZE).unwrap();
        let shared = Arc::clone(&room);
        let files = media_files(
            sources,
            &move |_, _| {
                // The request may now wait for long.
                let held = (ALLOCATED.get() - before) as usize;
                let room = 8 * SIZE - shared.available_permits();
                assert!(
                    held < room + (64 << 10),
                    "{held} bytes held, {room} counted"
                );
                Ok(Box::new(std::io::empty()))
            },
            &mut taken,
        );
        assert_eq!(files.unwrap().len(), 2);
    }

    #[test]
    fn a_download_that_fits_is_not_refused() {
        const SIZE: usize = 600 << 10;
        let room = Arc::new(Semaphore::new(SIZE));
        let mut taken = take_room(&room, 0).unwrap();
        let body = std::io::repeat(1).take(SIZE as u64);
        assert_eq!(download(body, 0, &mut taken).unwrap().len(), SIZE);
        assert_eq!(room.available_permits(), 0);
        let body = std::io::repeat(1).take(SIZE as u64 + 1);
        assert_eq!(
            download(body, 0, &mut taken).unwrap_err(),
            ApiError::overloaded()
        );
    }

    /// With every blocking thread busy downloading.
    #[test]
    fn media_is_counted_before_it_waits_for_a_thread() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        const ROOM: usize = 10_000;
        let (jobs, _waiting) = mpsc::unbounded_channel();
        let (hang_up, hanging) = std::sync::mpsc::channel::<()>();
        let hanging = std::sync::Mutex::new(hanging);
        let mut state = downloading_state(Worker::Language(jobs), ROOM, move |_| {
            let _ = hanging.lock().unwrap().recv();
            Err("the host hung up".to_owned())
        });
        Arc::get_mut(&mut state.0).unwrap().downloads = Arc::new(Semaphore::new(1));
        runtime.block_on(async move {
            let _hang_up = hang_up;
            let url = "https://example.com/v.mp4";
            assert_waits(&mut chat_with_video(&state, url)).await;
            let inline = inline_video(6000);
            assert_waits(&mut chat_with_video(&state, inline.url())).await;
            assert!(state.media_room.available_permits() <= ROOM - 6000);
            assert_overloaded(chat_with_video(&state, inline.url())).await;
            // One download at a time here.
            assert_overloaded(chat_with_video(&state, url)).await;
        });
    }

    #[test]
    fn the_files_of_a_request_share_one_limit() {
        let room = Arc::new(Semaphore::new(MAX_WAITING_MEDIA_BYTES));
        let mut taken = take_room(&room, 0).unwrap();
        let sources = vec![inline_video(33 << 20), inline_video(32 << 20)];
        let error = media_files(sources, &|_, _| Err(String::new()), &mut taken).unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(error.message.contains("more than 64 MiB"), "{error:?}");
    }

    #[tokio::test]
    async fn escaped_slashes_are_not_text() {
        use base64::Engine as _;
        let (jobs, mut waiting) = mpsc::unbounded_channel();
        let state = waiting_state(Worker::Language(jobs), 32 << 20);
        // Only slashes in base64.
        let file = vec![0xff; 3 << 20];
        let data = base64::engine::general_purpose::STANDARD.encode(&file);
        let url = format!("data:video/mp4;base64,{data}");
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": url}}]}]});
        let body = RequestBody {
            bytes: body.to_string().replace('/', "\\/").into(),
            room: state.take_media_room(0).unwrap(),
        };
        let answer = tokio::spawn(chat_completions(state.clone(), body));
        tokio::select! {
            job = waiting.recv() => assert!(job.is_some()),
            answer = answer => panic!("{}", answer.unwrap().status()),
        }
    }

    #[tokio::test]
    async fn large_images_are_taken() {
        let (jobs, mut waiting) = mpsc::unbounded_channel();
        let state = waiting_state(Worker::Language(jobs), 8 << 20);
        let url = format!("{}/chat/completions", serve_state(state.clone()).await);
        let client = reqwest::Client::new();
        let request = |size| tokio::spawn(client.post(&url).body(chat_with_image(size)).send());
        let first = request(3 << 20);
        let job = tokio::select! {
            job = waiting.recv() => job.unwrap(),
            response = first => panic!("{:?}", error_of(response.unwrap().unwrap()).await),
        };
        // Only the image keeps its room while the request waits.
        assert_eq!(state.media_room.available_permits(), (8 << 20) - (3 << 20));
        // A body that would not fit next to it is refused as it comes.
        assert_eq!(
            error_of(request(4 << 20).await.unwrap().unwrap()).await,
            (
                503,
                "server_error".to_owned(),
                "server_overloaded".to_owned()
            )
        );
        drop(job);
        assert_eq!(state.media_room.available_permits(), 8 << 20);
    }

    #[tokio::test]
    async fn too_large_bodies_get_an_openai_error() {
        let (jobs, _waiting) = mpsc::unbounded_channel();
        let state = waiting_state(Worker::Language(jobs), MAX_WAITING_MEDIA_BYTES);
        let base = serve_state(state.clone()).await;
        let client = reqwest::Client::new();
        let too_large = |response: reqwest::Response| async {
            assert_eq!(
                error_of(response).await,
                (
                    413,
                    "invalid_request_error".to_owned(),
                    "request_too_large".to_owned()
                )
            );
        };
        // Several times the limit: the answer still reaches the client.
        let text = "a".repeat(9 << 20);
        for (route, body) in [
            (
                "/chat/completions",
                json!({"messages": [{"role": "user", "content": text}]}),
            ),
            ("/completions", json!({"prompt": text})),
            ("/embeddings", json!({"input": text})),
            ("/images/generations", json!({"prompt": text})),
        ] {
            let request = client.post(format!("{base}{route}")).body(body.to_string());
            too_large(request.send().await.unwrap()).await;
        }
        for route in ["/audio/transcriptions", "/audio/translations"] {
            let request = client.post(format!("{base}{route}"));
            let body = vec![0; crate::media::MAX_AUDIO_BYTES + 1];
            too_large(request.body(body).send().await.unwrap()).await;
        }
        // Without a declared length.
        let chunks = stream::iter((0..3).map(|_| Ok::<_, std::io::Error>(vec![b' '; 1 << 20])));
        let request = client.post(format!("{base}/completions"));
        let body = reqwest::Body::wrap_stream(chunks);
        too_large(request.body(body).send().await.unwrap()).await;
        assert_eq!(
            state.media_room.available_permits(),
            MAX_WAITING_MEDIA_BYTES
        );
    }

    #[test]
    fn formats_subtitle_times() {
        assert_eq!(subtitle_time(0.0, ','), "00:00:00,000");
        assert_eq!(subtitle_time(3723.4567, ','), "01:02:03,457");
        assert_eq!(subtitle_time(30.0, '.'), "00:00:30.000");
        assert!(AudioFormat::parse("srt").is_ok());
        assert_eq!(
            AudioFormat::parse("mp3").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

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
        let (messages, sources) = chat_messages(request.messages, false).unwrap();
        assert!(sources.is_empty());
        assert_eq!(messages[0], ChatMessage::system("be brief"));
        assert_eq!(messages[1], ChatMessage::user("hi!"));
        assert_eq!(messages[2], ChatMessage::assistant(""));
        let options = request
            .common
            .options(Kind::Chat, &SamplingParams::greedy())
            .unwrap();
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
            request
                .common
                .options(Kind::Chat, &SamplingParams::greedy())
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
        assert!(check(json!({"logprobs": "yes"})).is_err());
        assert!(check(json!({"top_logprobs": 2})).is_err());
        assert!(check(json!({"logprobs": true, "top_logprobs": 21})).is_err());
        assert!(check(json!({"presence_penalty": 3})).is_err());
        assert!(check(json!({"response_format": {"type": "xml"}})).is_err());
        assert!(check(json!({"response_format": {"type": "json_schema"}})).is_err());
        let pattern = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "string", "pattern": "a+"}}});
        assert_eq!(
            check(json!({ "response_format": pattern }))
                .unwrap_err()
                .param
                .as_deref(),
            Some("response_format")
        );
        let image = json!([{"role": "user", "content": [{"type": "image_url"}]}]);
        let messages: Vec<RequestMessage> = serde_json::from_value(image).unwrap();
        assert!(chat_messages(messages, true).is_err());
        let audio = json!([{"role": "user", "content": [{"type": "input_audio"}]}]);
        let messages: Vec<RequestMessage> = serde_json::from_value(audio).unwrap();
        assert!(chat_messages(messages, true).is_err());
        assert!(chat_messages(Vec::new(), true).is_err());
        // Images and videos keep their URLs, in order.
        let parts = json!([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"}},
            {"type": "text", "text": "and"},
            {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
        ]}]);
        let messages = || -> Vec<RequestMessage> { serde_json::from_value(parts.clone()).unwrap() };
        // Remote URLs are refused by default, naming the flag.
        let refused = chat_messages(messages(), false).unwrap_err();
        assert_eq!(refused.status, StatusCode::BAD_REQUEST);
        assert!(
            refused.message.contains("--allow-media-urls"),
            "{}",
            refused.message
        );
        let (messages, sources) = chat_messages(messages(), true).unwrap();
        assert_eq!(messages[0].image_count(), 1);
        assert_eq!(messages[0].video_count(), 1);
        assert_eq!(messages[0].content, "and");
        assert_eq!(
            sources,
            [
                MediaSource::Image("data:image/png;base64,AAAA".to_owned()),
                MediaSource::Video("https://example.com/v.mp4".to_owned())
            ]
        );
        assert!(parse_json::<ChatRequest>(&Bytes::from_static(b"{")).is_err());
    }

    #[test]
    fn parses_generation_controls() {
        let common = |extra: Value| -> Common { serde_json::from_value(extra).unwrap() };
        let chat = common(json!({
            "logprobs": true, "top_logprobs": 3, "presence_penalty": 0.5,
            "frequency_penalty": -0.5, "stop_token_ids": [7], "thinking_budget": 64,
            "loop_detection": true,
            "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {
                "type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}
        }))
        .options(Kind::Chat, &SamplingParams::greedy())
        .unwrap();
        assert_eq!(chat.logprobs, Some(3));
        assert_eq!(chat.sampling.presence_penalty, 0.5);
        assert_eq!(chat.sampling.frequency_penalty, -0.5);
        assert_eq!(chat.stop_tokens, [7]);
        assert_eq!(chat.thinking_budget.unwrap().max_tokens, 64);
        assert!(chat.loop_detection.is_some());
        assert!(chat.json.is_some());

        let plain = common(json!({"logprobs": false, "response_format": {"type": "text"}}))
            .options(Kind::Chat, &SamplingParams::greedy())
            .unwrap();
        assert_eq!(plain.logprobs, None);
        assert!(plain.json.is_none());
        let object = common(json!({"response_format": {"type": "json_object"}}))
            .options(Kind::Chat, &SamplingParams::greedy())
            .unwrap();
        assert_eq!(*object.json.unwrap(), JsonGrammar::any_object());

        // Completions count alternatives in `logprobs` itself.
        let completion = common(json!({"logprobs": 2}))
            .options(Kind::Completion, &SamplingParams::greedy())
            .unwrap();
        assert_eq!(completion.logprobs, Some(2));
        assert!(
            common(json!({"logprobs": true}))
                .options(Kind::Completion, &SamplingParams::greedy())
                .is_err()
        );
    }

    #[test]
    fn logprobs_have_the_openai_shapes() {
        let t = |token: &str, logprob: f32| TokenLogprob {
            token: token.to_owned(),
            bytes: token.as_bytes().to_vec(),
            logprob,
        };
        let entries = [
            Logprobs {
                text_offset: 3,
                chosen: t("Hi", -0.5),
                top: vec![t("Hi", -0.5), t("Hey", -1.5)],
            },
            Logprobs {
                text_offset: 5,
                chosen: t("!", -0.25),
                top: vec![t("!", -0.25)],
            },
        ];
        assert_eq!(
            chat_logprobs(&entries),
            json!({"content": [
                {"token": "Hi", "logprob": -0.5, "bytes": [72, 105], "top_logprobs": [
                    {"token": "Hi", "logprob": -0.5, "bytes": [72, 105]},
                    {"token": "Hey", "logprob": -1.5, "bytes": [72, 101, 121]}]},
                {"token": "!", "logprob": -0.25, "bytes": [33], "top_logprobs": [
                    {"token": "!", "logprob": -0.25, "bytes": [33]}]}
            ], "refusal": null})
        );
        assert_eq!(
            completion_logprobs(&entries),
            json!({
                "tokens": ["Hi", "!"], "token_logprobs": [-0.5, -0.25],
                "top_logprobs": [{"Hi": -0.5, "Hey": -1.5}, {"!": -0.25}],
                "text_offset": [3, 5],
            })
        );
    }

    #[test]
    fn logprobs_wait_for_the_text_of_their_tokens() {
        let entry = |text_offset, token: &str| {
            let chosen = TokenLogprob {
                token: token.to_owned(),
                bytes: token.as_bytes().to_vec(),
                logprob: 0.0,
            };
            Some(Logprobs {
                text_offset,
                chosen,
                top: Vec::new(),
            })
        };
        let tokens = |entries: Vec<Logprobs>| -> String {
            entries.into_iter().map(|e| e.chosen.token).collect()
        };
        // "éB" is held back, for the stop string "BC".
        let mut held = HeldLogprobs::default();
        assert_eq!(tokens(held.push(entry(0, "é"), "é")), "é");
        assert_eq!(tokens(held.push(entry(1, "B"), "")), "");
        // "D" came instead of "C".
        assert_eq!(tokens(held.push(entry(2, "D"), "BD")), "BD");
        assert_eq!(tokens(held.push(entry(3, "B"), "")), "");
        assert_eq!(tokens(held.push(entry(4, "C"), "")), "");
        assert_eq!(held.entries.len(), 2);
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
