//! Loaded models and their sessions.
//!
//! The engine's types are `Rc`-based and GPU devices are not `Send`, so
//! every model lives on a thread of its own (the command-line server does
//! the same), with a single-threaded Tokio runtime and a `LocalSet`. The
//! JavaScript objects ([`NativeModel`], [`NativeSession`]) only hold the
//! sending end of the model's [`Command`] channel: each call sends a
//! command and returns a promise that the model's thread settles. Calls
//! run concurrently, interleaved token by token (a generation yields after
//! every token), so a tokenize or a generation in another session does not
//! wait for a long generation to end; a session runs one call at a time
//! and rejects others with `BUSY`.
//!
//! Tokens are streamed to the `onDelta` callback through a threadsafe
//! function (the JavaScript thread is never blocked), and a [`CancelToken`]
//! stops a generation before its next token or the next piece of its
//! prompt.
//!
//! An encoder checkpoint (see `webslm_models::supported_encoder_types`)
//! loads through the same [`NativeModel::load`] and answers
//! [`NativeModel::embed`]; the calls of language models reject on it with
//! `UNSUPPORTED_TASK`, and `embed` rejects the same way on a language
//! model. A speech recognition checkpoint (Whisper, see
//! `webslm_models::supported_speech_types`) answers
//! [`NativeModel::transcribe`] the same way.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use napi::Either;
use napi::bindgen_prelude::{Float32Array, FnArgs, Function, Object, Uint8Array, Uint32Array};
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi::{Env, Status};
use napi_derive::napi;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use webslm_bindings::error::{ABORTED, DISPOSED, ENGINE, UNSUPPORTED_DEVICE};
use webslm_bindings::generation::check_room;
use webslm_bindings::info::{LoraInfo, ModelInfo, WeightCacheOutcome};
use webslm_bindings::options::{
    AdapterOptionsJs, Device as DeviceJs, EmbedOptionsJs, ForwardOptionsJs, GenerateOptionsJs,
    LoadOptionsJs, parse_kwargs, parse_messages, parse_texts,
};
use webslm_bindings::speech::{TranscribeOptionsJs, decode_audio_file};
use webslm_bindings::{
    BindingError, GenerationSink, ModelKind, drive, parse_media, unsupported_call, wrong_task,
};
use webslm_core::{LocalDirSource, LoraAdapter};
use webslm_hub::QuantizedOutcome;
use webslm_models::{EncoderModel, LanguageModel, Logits, Session, SpeechModel, Step};
use webslm_native::source::open_source;
use webslm_native::{
    AdapterSpec, Device, LoadError, LoadRequest, Quant, QuantizedRoot, with_engine,
};
use webslm_ops::{Activations, Backend};

use crate::reply::{EmbedReply, ForwardReply, Reply, Responder};

/// Stops a call from JavaScript (`AbortSignal` listeners call
/// [`CancelToken::cancel`]). Shared with the model's thread.
#[napi]
#[derive(Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

#[napi]
impl CancelToken {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the call before its next token (or piece of prompt).
    #[napi]
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    #[napi(getter)]
    pub fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}

/// Settings of a load that only the native engine has.
#[napi(object)]
#[derive(Default)]
pub struct NativeLoadArgs {
    /// Directory of a PEFT LoRA adapter applied at load.
    pub adapter_dir: Option<String>,
    /// Directory of the converted-weight cache of a Hub snapshot
    /// (`<snapshot>/quantized`).
    pub weight_cache_dir: Option<String>,
    /// What the weights are converted from, `"org/name@sha"`.
    pub weight_cache_key: Option<String>,
    /// CPU threads (default: the available cores, capped by the cgroup CPU
    /// quota). The pool is sized by the first load of the process.
    pub threads: Option<u32>,
    /// Directory of the persistent prefix KV cache (`<cache>/prefix-kv`,
    /// shared with the command-line tool); unset: no prefix cache.
    pub prefix_cache_dir: Option<String>,
    /// Size limit of that directory, in bytes (default 4 GB).
    pub prefix_cache_bytes: Option<f64>,
    /// Size limit of the in-memory copy in front of it, in bytes (default
    /// 256 MB; 0 reads the directory directly).
    pub prefix_cache_memory_bytes: Option<f64>,
}

/// The prefix cache store `args` ask for.
fn prefix_store(args: &NativeLoadArgs) -> Option<webslm_native::prefix::StoreSpec> {
    use webslm_native::prefix::{DEFAULT_DISK_BYTES, DEFAULT_MEMORY_BYTES, StoreSpec};
    let dir = PathBuf::from(args.prefix_cache_dir.as_ref()?);
    let bytes = |v: Option<f64>, default: u64| {
        v.filter(|v| v.is_finite() && *v >= 0.0)
            .map_or(default, |v| v as u64)
    };
    let disk_bytes = bytes(args.prefix_cache_bytes, DEFAULT_DISK_BYTES);
    Some(
        match bytes(args.prefix_cache_memory_bytes, DEFAULT_MEMORY_BYTES) {
            0 => StoreSpec::Disk {
                dir,
                max_bytes: disk_bytes,
            },
            memory_bytes => StoreSpec::Tiered {
                memory_bytes,
                dir,
                disk_bytes,
            },
        },
    )
}

/// The `onDelta(text, tokenId, info)` callback, as JavaScript passes it.
type DeltaCallback<'a> = Function<'a, DeltaArgs, ()>;
/// The `onPrefill(done, total)` callback, as JavaScript passes it.
type PrefillCallback<'a> = Function<'a, PrefillArgs, ()>;
/// The arguments of `onDelta`, spread into three parameters.
type DeltaArgs = FnArgs<(String, u32, Option<Value>)>;
/// The arguments of `onPrefill`, spread into two parameters.
type PrefillArgs = FnArgs<(u32, u32)>;
/// A model's session slots, by id, with the length each publishes.
type Sessions<B> = RefCell<HashMap<u32, (Slot<B>, Arc<AtomicUsize>)>>;

/// `onDelta(text, tokenId, info)`.
type DeltaFn = ThreadsafeFunction<DeltaEvent, (), DeltaArgs, Status, false>;
/// `onPrefill(done, total)`.
type PrefillFn = ThreadsafeFunction<PrefillArgs, (), PrefillArgs, Status, false>;
/// The `onText(text)` callback of `transcribe`, as JavaScript passes it.
type TextCallback<'a> = Function<'a, String, ()>;
/// `onText(text)`.
type TextFn = ThreadsafeFunction<String, (), String, Status, false>;

/// One token, as passed to `onDelta`.
pub struct DeltaEvent {
    text: String,
    token: u32,
    info: Option<Value>,
}

/// What a model's thread is asked to do.
enum Command {
    Generate {
        session: u32,
        input: Input,
        options_json: String,
        on_delta: Option<DeltaFn>,
        on_prefill: Option<PrefillFn>,
        cancel: Option<CancelToken>,
        reply: Responder,
    },
    ApplyAdapter {
        dir: PathBuf,
        options_json: String,
        reply: Responder,
    },
    RemoveAdapter {
        reply: Responder,
    },
    CreateSession {
        session: NativeSession,
        reply: Responder,
    },
    Fork {
        from: u32,
        session: NativeSession,
        reply: Responder,
    },
    DisposeSession {
        session: u32,
    },
    ScoreContinuations {
        session: u32,
        prefix: Vec<u32>,
        continuations_json: String,
        reply: Responder,
    },
    ShiftContext {
        session: u32,
        keep: usize,
        drop: usize,
        reply: Responder,
    },
    Forward {
        session: u32,
        ids: Vec<u32>,
        options_json: String,
        reply: Responder,
    },
    Truncate {
        session: u32,
        len: usize,
        reply: Responder,
    },
    Reset {
        session: u32,
        reply: Responder,
    },
    Tokenize {
        text: String,
        add_special_tokens: bool,
        reply: Responder,
    },
    Detokenize {
        ids: Vec<u32>,
        skip_special_tokens: bool,
        reply: Responder,
    },
    RenderChat {
        messages_json: String,
        kwargs_json: String,
        reply: Responder,
    },
    Decide {
        request_json: String,
        options_json: String,
        reply: Responder,
    },
    Embed {
        texts_json: String,
        options_json: String,
        reply: Responder,
    },
    Transcribe {
        audio: AudioInput,
        options_json: String,
        on_text: Option<TextFn>,
        cancel: Option<CancelToken>,
        reply: Responder,
    },
}

/// The audio of a `transcribe` call.
enum AudioInput {
    /// Mono PCM samples (at the options' `sampleRate`, 16 kHz by default).
    Pcm(Vec<f32>),
    /// The bytes of a WAV file.
    File(Vec<u8>),
}

enum Input {
    /// Messages, and the description and bytes of their images and videos.
    Chat(String, Option<(String, Vec<u8>)>),
    Text(String),
}

/// The default session of a model, used by its own `chat` and `generate`.
const DEFAULT_SESSION: u32 = 0;

/// What the JavaScript objects of one model share.
struct Shared {
    commands: mpsc::UnboundedSender<Command>,
    next_session: AtomicU32,
}

impl Shared {
    fn send(&self, command: Command) -> Result<(), BindingError> {
        self.commands
            .send(command)
            .map_err(|_| BindingError::new(DISPOSED, "this model was unloaded"))
    }
}

/// A loaded checkpoint, running on its own thread.
#[napi]
pub struct NativeModel {
    shared: Option<Arc<Shared>>,
    info: Arc<Mutex<Value>>,
    default_session: NativeSession,
}

/// An independent conversation (KV cache) over a model.
#[napi]
pub struct NativeSession {
    id: u32,
    shared: Option<Arc<Shared>>,
    length: Arc<AtomicUsize>,
}

impl NativeSession {
    fn new(shared: &Arc<Shared>, id: u32) -> Self {
        Self {
            id,
            shared: Some(Arc::clone(shared)),
            length: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn shared(&self) -> Result<&Arc<Shared>, BindingError> {
        self.shared
            .as_ref()
            .ok_or_else(|| BindingError::new(DISPOSED, "this session was disposed"))
    }
}

/// Sends the command `build` makes with a fresh responder, and returns its
/// promise (rejected at once when the model is gone).
fn call<'env>(
    env: &'env Env,
    shared: Result<&Arc<Shared>, BindingError>,
    build: impl FnOnce(&Arc<Shared>, Responder) -> Command,
) -> napi::Result<Object<'env>> {
    let (reply, promise) = Responder::new(env)?;
    match shared {
        Ok(shared) => {
            // On failure the command, and its responder, come back in the
            // error: reject through it.
            if let Err(mpsc::error::SendError(command)) = shared.commands.send(build(shared, reply))
                && let Some(reply) = command.into_responder()
            {
                reply.reject(BindingError::new(DISPOSED, "this model was unloaded"));
            }
        }
        Err(error) => reply.reject(error),
    }
    Ok(promise)
}

impl Command {
    fn into_responder(self) -> Option<Responder> {
        match self {
            Command::Generate { reply, .. }
            | Command::ApplyAdapter { reply, .. }
            | Command::RemoveAdapter { reply }
            | Command::CreateSession { reply, .. }
            | Command::Fork { reply, .. }
            | Command::ScoreContinuations { reply, .. }
            | Command::ShiftContext { reply, .. }
            | Command::Forward { reply, .. }
            | Command::Truncate { reply, .. }
            | Command::Reset { reply, .. }
            | Command::Tokenize { reply, .. }
            | Command::Detokenize { reply, .. }
            | Command::RenderChat { reply, .. }
            | Command::Decide { reply, .. }
            | Command::Embed { reply, .. }
            | Command::Transcribe { reply, .. } => Some(reply),
            Command::DisposeSession { .. } => None,
        }
    }

    /// The JavaScript name of the call.
    fn name(&self) -> &'static str {
        match self {
            Command::Generate { .. } => "generate",
            Command::ApplyAdapter { .. } => "applyAdapter",
            Command::RemoveAdapter { .. } => "removeAdapter",
            Command::CreateSession { .. } => "createSession",
            Command::Fork { .. } => "fork",
            Command::DisposeSession { .. } => "dispose",
            Command::ScoreContinuations { .. } => "scoreContinuations",
            Command::ShiftContext { .. } => "shiftContext",
            Command::Forward { .. } => "score",
            Command::Truncate { .. } => "truncate",
            Command::Reset { .. } => "reset",
            Command::Tokenize { .. } => "tokenize",
            Command::Detokenize { .. } => "detokenize",
            Command::RenderChat { .. } => "renderChat",
            Command::Decide { .. } => "decide",
            Command::Embed { .. } => "embed",
            Command::Transcribe { .. } => "transcribe",
        }
    }
}

/// The threadsafe functions of a generation's callbacks.
fn generation_callbacks(
    on_delta: Option<DeltaCallback<'_>>,
    on_prefill: Option<PrefillCallback<'_>>,
) -> napi::Result<(Option<DeltaFn>, Option<PrefillFn>)> {
    let on_delta = match on_delta {
        Some(f) => Some(
            f.build_threadsafe_function::<DeltaEvent>()
                .callee_handled::<false>()
                .build_callback(|ctx| {
                    Ok(FnArgs::from((
                        ctx.value.text,
                        ctx.value.token,
                        ctx.value.info,
                    )))
                })?,
        ),
        None => None,
    };
    let on_prefill = match on_prefill {
        Some(f) => Some(
            f.build_threadsafe_function::<PrefillArgs>()
                .callee_handled::<false>()
                .build()?,
        ),
        None => None,
    };
    Ok((on_delta, on_prefill))
}

/// The generation methods shared by models (their default session) and
/// sessions.
#[allow(clippy::too_many_arguments)]
fn generate<'env>(
    env: &'env Env,
    shared: Result<&Arc<Shared>, BindingError>,
    session: u32,
    input: Input,
    options_json: String,
    on_delta: Option<DeltaCallback<'_>>,
    on_prefill: Option<PrefillCallback<'_>>,
    cancel: Option<&CancelToken>,
) -> napi::Result<Object<'env>> {
    let (on_delta, on_prefill) = generation_callbacks(on_delta, on_prefill)?;
    let cancel = cancel.cloned();
    call(env, shared, |_, reply| Command::Generate {
        session,
        input,
        options_json,
        on_delta,
        on_prefill,
        cancel,
        reply,
    })
}

#[napi]
impl NativeModel {
    /// Loads the checkpoint in directory `dir` on a new thread.
    /// `options_json` holds the load options of the WebAssembly engine
    /// (`format`, `contextLength`, `deterministic`, `activations`, `device`:
    /// `"auto"`, `"gpu"` (or `"webgpu"`) or `"cpu"`, `adapterScale`,
    /// `adapterMode`, `vision`, `kvCache`, `kvResidual`, `kvBudget`); `args`
    /// what only the native engine takes. Resolves to
    /// the model; `info()` describes it.
    #[napi(ts_return_type = "Promise<NativeModel>")]
    pub fn load<'env>(
        env: &'env Env,
        dir: String,
        options_json: String,
        args: Option<NativeLoadArgs>,
    ) -> napi::Result<Object<'env>> {
        let (reply, promise) = Responder::new(env)?;
        let args = args.unwrap_or_default();
        let prefix = prefix_store(&args);
        match load_request(&dir, &options_json, args) {
            Ok((request, threads)) => spawn_model(request, threads, prefix, reply),
            Err(error) => reply.reject(error),
        }
        Ok(promise)
    }

    /// Describes the model (see `ModelInfo` in `webslm-bindings`, plus
    /// `device`: `"gpu"` or `"cpu"`).
    #[napi(ts_return_type = "Record<string, unknown>")]
    pub fn info(&self) -> Value {
        self.info.lock().map_or(Value::Null, |info| info.clone())
    }

    /// Applies the PEFT LoRA adapter in directory `dir`, replacing the one
    /// applied before. `options_json`: `{ scale?: number }`.
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn apply_adapter<'env>(
        &self,
        env: &'env Env,
        dir: String,
        options_json: String,
    ) -> napi::Result<Object<'env>> {
        call(env, self.shared(), |_, reply| Command::ApplyAdapter {
            dir: PathBuf::from(dir),
            options_json,
            reply,
        })
    }

    /// Removes the adapter. Resolves to its description, or `null`.
    #[napi(ts_return_type = "Promise<Record<string, unknown> | null>")]
    pub fn remove_adapter<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        call(env, self.shared(), |_, reply| Command::RemoveAdapter {
            reply,
        })
    }

    /// A new, empty session over the same weights.
    #[napi(ts_return_type = "Promise<NativeSession>")]
    pub fn create_session<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        call(env, self.shared(), |shared, reply| Command::CreateSession {
            session: NativeSession::new(
                shared,
                shared.next_session.fetch_add(1, Ordering::Relaxed),
            ),
            reply,
        })
    }

    /// Answers a conversation in the default session (see
    /// [`NativeSession::chat`]).
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn chat<'env>(
        &self,
        env: &'env Env,
        messages_json: String,
        options_json: String,
        on_delta: Option<DeltaCallback<'_>>,
        on_prefill: Option<PrefillCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        self.default_session.chat(
            env,
            messages_json,
            options_json,
            on_delta,
            on_prefill,
            cancel,
        )
    }

    /// Answers a conversation with images or videos in the default session
    /// (see [`NativeSession::chat_with_media`]).
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    #[allow(clippy::too_many_arguments)]
    pub fn chat_with_media<'env>(
        &self,
        env: &'env Env,
        messages_json: String,
        options_json: String,
        media_json: String,
        media_data: Uint8Array,
        on_delta: Option<DeltaCallback<'_>>,
        on_prefill: Option<PrefillCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        self.default_session.chat_with_media(
            env,
            messages_json,
            options_json,
            media_json,
            media_data,
            on_delta,
            on_prefill,
            cancel,
        )
    }

    /// Completes raw text in the default session.
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn generate<'env>(
        &self,
        env: &'env Env,
        prompt: String,
        options_json: String,
        on_delta: Option<DeltaCallback<'_>>,
        on_prefill: Option<PrefillCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        self.default_session
            .generate(env, prompt, options_json, on_delta, on_prefill, cancel)
    }

    /// Clears the default session.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn reset<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        self.default_session.reset(env)
    }

    /// Encodes text into token ids.
    #[napi(ts_return_type = "Promise<Uint32Array>")]
    pub fn tokenize<'env>(
        &self,
        env: &'env Env,
        text: String,
        add_special_tokens: bool,
    ) -> napi::Result<Object<'env>> {
        call(env, self.shared(), |_, reply| Command::Tokenize {
            text,
            add_special_tokens,
            reply,
        })
    }

    /// Decodes token ids into text.
    #[napi(ts_return_type = "Promise<string>")]
    pub fn detokenize<'env>(
        &self,
        env: &'env Env,
        ids: Uint32Array,
        skip_special_tokens: bool,
    ) -> napi::Result<Object<'env>> {
        let ids = ids.to_vec();
        call(env, self.shared(), |_, reply| Command::Detokenize {
            ids,
            skip_special_tokens,
            reply,
        })
    }

    /// Renders a conversation with the chat template, ending with the header
    /// of a new assistant turn.
    #[napi(ts_return_type = "Promise<string>")]
    pub fn render_chat<'env>(
        &self,
        env: &'env Env,
        messages_json: String,
        kwargs_json: String,
    ) -> napi::Result<Object<'env>> {
        call(env, self.shared(), |_, reply| Command::RenderChat {
            messages_json,
            kwargs_json,
            reply,
        })
    }

    /// Embeds texts with an encoder. `texts_json` is a JSON array of
    /// strings, `options_json` `{ pooling?, normalize? }` (see
    /// `EmbedOptionsJs`). Resolves to `{ data: Float32Array, dimensions,
    /// tokens: Uint32Array }`: the vectors one after the other and the
    /// number of tokens read from each text. Rejects with
    /// `UNSUPPORTED_TASK` on a language model.
    #[napi(
        ts_return_type = "Promise<{ data: Float32Array; dimensions: number; tokens: Uint32Array }>"
    )]
    pub fn embed<'env>(
        &self,
        env: &'env Env,
        texts_json: String,
        options_json: String,
    ) -> napi::Result<Object<'env>> {
        call(env, self.shared(), |_, reply| Command::Embed {
            texts_json,
            options_json,
            reply,
        })
    }

    /// Typed decisions from an encoder head or explicit causal-LM scoring.
    #[napi(ts_return_type = "Promise<unknown>")]
    pub fn decide<'env>(
        &self,
        env: &'env Env,
        request_json: String,
        options_json: String,
    ) -> napi::Result<Object<'env>> {
        call(env, self.shared(), |_, reply| Command::Decide {
            request_json,
            options_json,
            reply,
        })
    }

    /// Transcribes speech with a speech recognition model (Whisper).
    /// `audio` is mono PCM (`Float32Array`, at `sampleRate`, 16 kHz by
    /// default) or the bytes of a WAV file (`Uint8Array`); `options_json`
    /// `{ language?, task?: "transcribe" | "translate", maxNewTokens?,
    /// sampleRate? }`. `on_text(text)` receives the text as it is
    /// generated; `cancel` stops the transcription (`stopped: true`).
    /// Resolves to `{ text, language, duration, segments, tokens, stopped,
    /// pieces }`, `pieces` the number of `on_text` calls (they can arrive
    /// after the result). Rejects with `UNSUPPORTED_TASK` on other models.
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn transcribe<'env>(
        &self,
        env: &'env Env,
        audio: Either<Float32Array, Uint8Array>,
        options_json: String,
        on_text: Option<TextCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        let audio = match audio {
            Either::A(pcm) => AudioInput::Pcm(pcm.to_vec()),
            Either::B(bytes) => AudioInput::File(bytes.to_vec()),
        };
        let on_text = match on_text {
            Some(f) => Some(
                f.build_threadsafe_function::<String>()
                    .callee_handled::<false>()
                    .build()?,
            ),
            None => None,
        };
        let cancel = cancel.cloned();
        call(env, self.shared(), |_, reply| Command::Transcribe {
            audio,
            options_json,
            on_text,
            cancel,
            reply,
        })
    }

    /// Releases the model: its thread stops once the calls already sent and
    /// the sessions still open are done.
    #[napi]
    pub fn free(&mut self) {
        self.shared = None;
        self.default_session.free();
    }
}

impl NativeModel {
    fn shared(&self) -> Result<&Arc<Shared>, BindingError> {
        self.shared
            .as_ref()
            .ok_or_else(|| BindingError::new(DISPOSED, "this model was unloaded"))
    }
}

#[napi]
impl NativeSession {
    /// Answers a conversation: `messages_json` is a JSON array of
    /// `{ role, content }`, `options_json` the generation options of the
    /// WebAssembly engine. `on_delta(text, tokenId, info)` runs after every
    /// token (`info`: `null` or `{ logprob, topLogprobs, forced }`),
    /// `on_prefill(done, total)` after every piece of the prompt; `cancel`
    /// stops the generation (`finishReason: "aborted"`). Resolves to the
    /// generation's summary.
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn chat<'env>(
        &self,
        env: &'env Env,
        messages_json: String,
        options_json: String,
        on_delta: Option<DeltaCallback<'_>>,
        on_prefill: Option<PrefillCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        generate(
            env,
            self.shared(),
            self.id,
            Input::Chat(messages_json, None),
            options_json,
            on_delta,
            on_prefill,
            cancel,
        )
    }

    /// Answers a conversation whose messages hold image or video parts,
    /// with a vision-language model: `media_json` describes the images and
    /// videos (one per part, in order) and `media_data` holds their pixels
    /// or image files back to back (see `webslm_bindings::media`). Same
    /// callbacks and result as [`NativeSession::chat`].
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    #[allow(clippy::too_many_arguments)]
    pub fn chat_with_media<'env>(
        &self,
        env: &'env Env,
        messages_json: String,
        options_json: String,
        media_json: String,
        media_data: Uint8Array,
        on_delta: Option<DeltaCallback<'_>>,
        on_prefill: Option<PrefillCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        generate(
            env,
            self.shared(),
            self.id,
            Input::Chat(messages_json, Some((media_json, media_data.to_vec()))),
            options_json,
            on_delta,
            on_prefill,
            cancel,
        )
    }

    /// Completes raw text, without the chat template.
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn generate<'env>(
        &self,
        env: &'env Env,
        prompt: String,
        options_json: String,
        on_delta: Option<DeltaCallback<'_>>,
        on_prefill: Option<PrefillCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        generate(
            env,
            self.shared(),
            self.id,
            Input::Text(prompt),
            options_json,
            on_delta,
            on_prefill,
            cancel,
        )
    }

    /// A new session holding a copy of this one's cache.
    #[napi(ts_return_type = "Promise<NativeSession>")]
    pub fn fork<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        let from = self.id;
        call(env, self.shared(), |shared, reply| Command::Fork {
            from,
            session: NativeSession::new(
                shared,
                shared.next_session.fetch_add(1, Ordering::Relaxed),
            ),
            reply,
        })
    }

    /// Log-probabilities of several continuations of one prefix.
    #[napi(ts_return_type = "Promise<Float32Array[]>")]
    pub fn score_continuations<'env>(
        &self,
        env: &'env Env,
        prefix: Uint32Array,
        continuations_json: String,
    ) -> napi::Result<Object<'env>> {
        let prefix = prefix.to_vec();
        let session = self.id;
        call(env, self.shared(), |_, reply| Command::ScoreContinuations {
            session,
            prefix,
            continuations_json,
            reply,
        })
    }

    /// Drops `drop` cached positions after the first `keep` and recomputes
    /// the rest. Resolves to the new length.
    #[napi(ts_return_type = "Promise<number>")]
    pub fn shift_context<'env>(
        &self,
        env: &'env Env,
        keep: u32,
        drop: u32,
    ) -> napi::Result<Object<'env>> {
        let session = self.id;
        call(env, self.shared(), |_, reply| Command::ShiftContext {
            session,
            keep: keep as usize,
            drop: drop as usize,
            reply,
        })
    }

    /// Teacher-forced pass appending `ids` (`options_json`: `{ logits?:
    /// "all" | "last" | "none", hiddenStates?: number[] }`).
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn score<'env>(
        &self,
        env: &'env Env,
        ids: Uint32Array,
        options_json: String,
    ) -> napi::Result<Object<'env>> {
        let ids = ids.to_vec();
        let session = self.id;
        call(env, self.shared(), |_, reply| Command::Forward {
            session,
            ids,
            options_json,
            reply,
        })
    }

    /// One decode step with a token chosen by the caller (`options_json`:
    /// `{ logits?: boolean, hiddenStates?: number[] }`).
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn step<'env>(
        &self,
        env: &'env Env,
        id: u32,
        options_json: String,
    ) -> napi::Result<Object<'env>> {
        let session = self.id;
        call(env, self.shared(), |_, reply| Command::Forward {
            session,
            ids: vec![id],
            options_json,
            reply,
        })
    }

    /// Keeps the first `len` positions. Resolves to the new length.
    #[napi(ts_return_type = "Promise<number>")]
    pub fn truncate<'env>(&self, env: &'env Env, len: u32) -> napi::Result<Object<'env>> {
        let session = self.id;
        call(env, self.shared(), |_, reply| Command::Truncate {
            session,
            len: len as usize,
            reply,
        })
    }

    /// Empties the cache.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn reset<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        let session = self.id;
        call(env, self.shared(), |_, reply| Command::Reset {
            session,
            reply,
        })
    }

    /// Positions in the cache (as of the last call that finished).
    #[napi(getter)]
    pub fn length(&self) -> u32 {
        self.length.load(Ordering::Relaxed) as u32
    }

    /// Releases the session.
    #[napi]
    pub fn free(&mut self) {
        if let Some(shared) = self.shared.take() {
            let _ = shared.send(Command::DisposeSession { session: self.id });
        }
    }
}

/// The load of `dir` that `options_json` and `args` ask for, and the
/// thread count asked for.
fn load_request(
    dir: &str,
    options_json: &str,
    args: NativeLoadArgs,
) -> Result<(LoadRequest, Option<usize>), BindingError> {
    let mut parsed = LoadOptionsJs::parse(options_json)?;
    // `format: "auto"`: Q8_0 unless it does not fit, decided against this
    // machine's memory and GPU (as `--quant auto` does).
    let auto_format = parsed.format.as_deref() == Some("auto")
        // An encoder or a speech model without `format` loads in f32 (see
        // `load_encoder`).
        || ((parsed.format.is_none() || parsed.default_format)
            && (webslm_native::is_encoder(std::path::Path::new(dir))
                || webslm_native::is_speech(std::path::Path::new(dir))));
    if auto_format {
        parsed.format = None;
    }
    let options = parsed.to_load_options()?;
    let device = match parsed.device()? {
        DeviceJs::Cpu => Device::Cpu,
        DeviceJs::WebGpu => Device::Gpu,
        DeviceJs::Auto => Device::Auto,
    };
    let adapter = match args.adapter_dir {
        Some(adapter_dir) => Some(AdapterSpec {
            id: adapter_dir.clone(),
            dir: PathBuf::from(adapter_dir),
            scale: parsed.adapter_scale()?,
            mode: options.adapter_mode,
        }),
        None => None,
    };
    let quantized_dir = match (args.weight_cache_dir, args.weight_cache_key) {
        (Some(dir), Some(key)) => Some(QuantizedRoot {
            dir: PathBuf::from(dir),
            key,
        }),
        _ => None,
    };
    let request = LoadRequest {
        dir: PathBuf::from(dir),
        format: if auto_format {
            Quant::Auto
        } else {
            Quant::Format(options.weight_format)
        },
        activations: options.activations,
        context_length: options.context_length,
        kv_cache: options.kv_cache,
        kv_eviction: options.kv_eviction,
        adapter,
        device,
        quantized_dir,
        deterministic: options.deterministic,
        vision: options.vision,
        mtp: options.mtp,
    };
    Ok((request, args.threads.map(|t| t as usize)))
}

/// The stable code of a failed load.
pub(crate) fn load_error(error: LoadError) -> BindingError {
    match error {
        LoadError::Model(e) => BindingError::from(e),
        LoadError::Adapter { source, .. } => BindingError::from(source),
        LoadError::NoGpu(reason) => BindingError::new(
            UNSUPPORTED_DEVICE,
            format!("device gpu: no GPU device ({reason})"),
        ),
        LoadError::Settings(reason) => BindingError::invalid_argument(reason),
    }
}

/// `info().weightCache` from what the converted-weight cache did.
fn weight_cache_outcome(
    outcome: Option<&QuantizedOutcome>,
    error: Option<&String>,
) -> WeightCacheOutcome {
    match (outcome, error) {
        (_, Some(_)) => WeightCacheOutcome {
            status: "failed",
            ..WeightCacheOutcome::default()
        },
        (
            Some(QuantizedOutcome::Reused {
                weights,
                bytes,
                misses,
            }),
            None,
        ) => WeightCacheOutcome {
            status: "hit",
            weights: *weights,
            bytes: *bytes,
            misses: *misses,
        },
        (Some(QuantizedOutcome::Written { weights, bytes, .. }), None) => WeightCacheOutcome {
            status: "written",
            weights: *weights,
            bytes: *bytes,
            misses: 0,
        },
        _ => WeightCacheOutcome::default(),
    }
}

/// Loads `request` on a new thread and serves its commands there; `reply`
/// resolves to the [`NativeModel`] once loaded.
fn spawn_model(
    request: LoadRequest,
    threads: Option<usize>,
    prefix: Option<webslm_native::prefix::StoreSpec>,
    reply: Responder,
) {
    let spawned = std::thread::Builder::new()
        .name("webslm model".to_owned())
        .spawn(move || {
            crate::configure_threads(threads);
            if webslm_native::is_encoder(&request.dir) {
                return run_encoder(&request, reply);
            }
            if webslm_native::is_speech(&request.dir) {
                return run_speech(&request, reply);
            }
            // GPU devices are not `Send`: the model is loaded on the thread
            // that runs it.
            let loaded = match webslm_native::load(&request, &mut |_| {}) {
                Ok(loaded) => loaded,
                Err(e) => return reply.reject(load_error(e)),
            };
            let runtime = match tokio::runtime::Builder::new_current_thread().build() {
                Ok(rt) => rt,
                Err(e) => return reply.reject(BindingError::new(ENGINE, e.to_string())),
            };
            let (commands, receiver) = mpsc::unbounded_channel();
            let shared = Arc::new(Shared {
                commands,
                next_session: AtomicU32::new(DEFAULT_SESSION + 1),
            });
            let weight_cache =
                weight_cache_outcome(loaded.quantized.as_ref(), loaded.quantized_error.as_ref());
            let gpu_adapter = match &loaded.engine {
                webslm_native::Engine::Gpu(lm) => {
                    let info = lm.model.backend().adapter_info();
                    Some(format!("{} ({:?})", info.name, info.backend))
                }
                webslm_native::Engine::Cpu(_) => None,
            };
            let info = Arc::new(Mutex::new(Value::Null));
            let local = tokio::task::LocalSet::new();
            let fingerprint = webslm_native::prefix::fingerprint_parts(&request, &loaded);
            with_engine!(loaded.engine, lm => {
                let prefix_cache = prefix.as_ref().map(|spec| {
                    webslm_native::prefix::prefix_cache(
                        &lm,
                        &fingerprint,
                        webslm_native::prefix::open_store(spec),
                    )
                });
                let mut core = Core::new(lm, request.dir.clone(), Arc::clone(&info));
                core.prefix_cache = prefix_cache;
                let mut description = core.describe();
                description.device_note = loaded.note.clone();
                description.adapter = gpu_adapter;
                description.weight_cache = weight_cache;
                core.set_info(&description);
                let default_session = NativeSession::new(&shared, DEFAULT_SESSION);
                if let Err(e) =
                    core.insert_session(DEFAULT_SESSION, Arc::clone(&default_session.length))
                {
                    return reply.reject(e);
                }
                reply.resolve(Reply::Model(NativeModel {
                    shared: Some(shared),
                    info,
                    default_session,
                }));
                local.block_on(&runtime, serve(Rc::new(core), receiver));
                // Calls still running finish before the thread ends.
                runtime.block_on(local);
            });
        });
    if let Err(e) = spawned {
        // The closure (and the responder in it) was dropped: its promise is
        // rejected by the drop. Nothing else to do.
        let _ = e;
    }
}

/// Loads the encoder of `request` on this thread and serves its commands
/// (`embed`, `tokenize`, `detokenize`; the others reject with
/// `UNSUPPORTED_TASK`) until every JavaScript object of the model is
/// released.
fn run_encoder(request: &LoadRequest, reply: Responder) {
    let loaded = match webslm_native::load_encoder(request) {
        Ok(loaded) => loaded,
        Err(e) => return reply.reject(load_error(e)),
    };
    let runtime = match tokio::runtime::Builder::new_current_thread().build() {
        Ok(rt) => rt,
        Err(e) => return reply.reject(BindingError::new(ENGINE, e.to_string())),
    };
    let (commands, mut receiver) = mpsc::unbounded_channel();
    let shared = Arc::new(Shared {
        commands,
        next_session: AtomicU32::new(DEFAULT_SESSION + 1),
    });
    let info = Arc::new(Mutex::new(Value::Null));
    webslm_native::with_encoder!(loaded.engine, encoder => {
        let mut description = describe_encoder(&encoder);
        description.device_note = loaded.note.clone();
        let backend: &dyn std::any::Any = encoder.backend();
        if let Some(gpu) = backend.downcast_ref::<webslm_gpu::GpuBackend>() {
            let adapter = gpu.adapter_info();
            description.adapter = Some(format!("{} ({:?})", adapter.name, adapter.backend));
        }
        publish_info(&info, &description);
        let default_session = NativeSession::new(&shared, DEFAULT_SESSION);
        reply.resolve(Reply::Model(NativeModel {
            shared: Some(shared),
            info,
            default_session,
        }));
        let encoder = Rc::new(encoder);
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async {
            while let Some(command) = receiver.recv().await {
                let encoder = Rc::clone(&encoder);
                tokio::task::spawn_local(async move { run_encoder_command(&encoder, command).await });
            }
        });
        runtime.block_on(local);
    });
}

/// The description of an encoder (the caller adds what the load decided).
fn describe_encoder<B: Backend + 'static>(encoder: &EncoderModel<B>) -> ModelInfo {
    let any: &dyn std::any::Any = encoder.backend();
    match any.downcast_ref::<webslm_cpu::CpuBackend>() {
        Some(cpu) => {
            let mut info = ModelInfo::encoder(
                encoder,
                (
                    cpu.isa().name(),
                    cpu.is_deterministic(),
                    webslm_cpu::num_threads(),
                ),
            );
            info.activations = cpu.activations().as_str();
            info
        }
        None => {
            let mut info = ModelInfo::encoder(encoder, ("gpu", false, 1));
            info.activations = Activations::F32.as_str();
            info
        }
    }
}

/// One command sent to an encoder.
async fn run_encoder_command<B: Backend>(encoder: &EncoderModel<B>, command: Command) {
    match command {
        Command::Decide {
            request_json,
            options_json,
            reply,
        } => {
            let result = async {
                let (request, options) =
                    webslm_bindings::decision::parse(&request_json, &options_json)?;
                let result = encoder.decide(&request, &options).await?;
                Ok(Reply::Json(serde_json::to_value(result).map_err(|e| {
                    BindingError::new(webslm_bindings::error::ENGINE, e.to_string())
                })?))
            }
            .await;
            reply.settle(result);
        }
        Command::Embed {
            texts_json,
            options_json,
            reply,
        } => {
            let result = async {
                let texts = parse_texts(&texts_json)?;
                let options = EmbedOptionsJs::parse(&options_json)?.to_embed_options()?;
                let embeddings = encoder.embed(&texts, &options).await?;
                Ok(Reply::Embeddings(EmbedReply {
                    tokens: embeddings.tokens.iter().map(|&n| n as u32).collect(),
                    dimensions: embeddings.dimensions,
                    data: embeddings.data,
                }))
            }
            .await;
            reply.settle(result);
        }
        Command::Tokenize {
            text,
            add_special_tokens,
            reply,
        } => reply.settle(
            encoder
                .tokenizer()
                .encode(&text, add_special_tokens)
                .map(Reply::Ids)
                .map_err(BindingError::from),
        ),
        Command::Detokenize {
            ids,
            skip_special_tokens,
            reply,
        } => reply.settle(
            encoder
                .tokenizer()
                .decode(&ids, skip_special_tokens)
                .map(Reply::Text)
                .map_err(BindingError::from),
        ),
        // Nothing to clear.
        Command::Reset { reply, .. } => reply.resolve(Reply::Unit),
        other => {
            let name = other.name();
            if let Some(reply) = other.into_responder() {
                reply.reject(match name {
                    "transcribe" => unsupported_call(name, ModelKind::Encoder),
                    _ => wrong_task(name, true),
                });
            }
        }
    }
}

/// Loads the speech model of `request` on this thread and serves its
/// commands (`transcribe`, `tokenize`, `detokenize`; the others reject
/// with `UNSUPPORTED_TASK`) until every JavaScript object of the model is
/// released.
fn run_speech(request: &LoadRequest, reply: Responder) {
    let loaded = match webslm_native::load_speech(request) {
        Ok(loaded) => loaded,
        Err(e) => return reply.reject(load_error(e)),
    };
    let runtime = match tokio::runtime::Builder::new_current_thread().build() {
        Ok(rt) => rt,
        Err(e) => return reply.reject(BindingError::new(ENGINE, e.to_string())),
    };
    let (commands, mut receiver) = mpsc::unbounded_channel();
    let shared = Arc::new(Shared {
        commands,
        next_session: AtomicU32::new(DEFAULT_SESSION + 1),
    });
    let info = Arc::new(Mutex::new(Value::Null));
    webslm_native::with_speech!(loaded.engine, model => {
        let mut description = describe_speech(&model);
        description.device_note = loaded.note.clone();
        let backend: &dyn std::any::Any = model.backend();
        if let Some(gpu) = backend.downcast_ref::<webslm_gpu::GpuBackend>() {
            let adapter = gpu.adapter_info();
            description.adapter = Some(format!("{} ({:?})", adapter.name, adapter.backend));
        }
        publish_info(&info, &description);
        let default_session = NativeSession::new(&shared, DEFAULT_SESSION);
        reply.resolve(Reply::Model(NativeModel {
            shared: Some(shared),
            info,
            default_session,
        }));
        let model = Rc::new(model);
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async {
            while let Some(command) = receiver.recv().await {
                let model = Rc::clone(&model);
                tokio::task::spawn_local(async move { run_speech_command(&model, command).await });
            }
        });
        runtime.block_on(local);
    });
}

/// The description of a speech model (the caller adds what the load
/// decided).
fn describe_speech<B: Backend + 'static>(model: &SpeechModel<B>) -> ModelInfo {
    let any: &dyn std::any::Any = model.backend();
    match any.downcast_ref::<webslm_cpu::CpuBackend>() {
        Some(cpu) => {
            let mut info = ModelInfo::speech(
                model,
                (
                    cpu.isa().name(),
                    cpu.is_deterministic(),
                    webslm_cpu::num_threads(),
                ),
            );
            info.activations = cpu.activations().as_str();
            info
        }
        None => {
            let mut info = ModelInfo::speech(model, ("gpu", false, 1));
            info.activations = Activations::F32.as_str();
            info
        }
    }
}

/// One command sent to a speech model.
async fn run_speech_command<B: Backend>(model: &SpeechModel<B>, command: Command) {
    match command {
        Command::Decide { reply, .. } => reply.reject(BindingError::invalid_argument(
            "speech models do not support decisions",
        )),

        Command::Transcribe {
            audio,
            options_json,
            on_text,
            cancel,
            reply,
        } => {
            let result = async {
                let options = TranscribeOptionsJs::parse(&options_json)?;
                let audio = match audio {
                    AudioInput::Pcm(samples) => options.pcm(samples)?,
                    AudioInput::File(bytes) => decode_audio_file(&bytes)?,
                };
                let cancel = cancel.unwrap_or_default();
                if cancel.cancelled() {
                    return Err(BindingError::new(
                        ABORTED,
                        "the transcription was cancelled",
                    ));
                }
                // The pieces of text sent, so that the caller can wait for
                // them all (they and the result travel on different queues).
                let mut pieces = 0usize;
                let result = webslm_bindings::speech::transcribe(
                    model,
                    &audio,
                    &options,
                    async |text: &str| {
                        if let Some(f) = on_text.as_ref().filter(|_| !text.is_empty()) {
                            f.call(text.to_owned(), ThreadsafeFunctionCallMode::NonBlocking);
                            pieces += 1;
                        }
                        !cancel.cancelled()
                    },
                )
                .await?;
                let mut value = serde_json::to_value(result)
                    .map_err(|e| BindingError::new(ENGINE, e.to_string()))?;
                value["pieces"] = pieces.into();
                Ok(Reply::Json(value))
            }
            .await;
            reply.settle(result);
        }
        Command::Tokenize {
            text,
            add_special_tokens,
            reply,
        } => reply.settle(
            model
                .tokenizer()
                .encode(&text, add_special_tokens)
                .map(Reply::Ids)
                .map_err(BindingError::from),
        ),
        Command::Detokenize {
            ids,
            skip_special_tokens,
            reply,
        } => reply.settle(
            model
                .tokenizer()
                .decode(&ids, skip_special_tokens)
                .map(Reply::Text)
                .map_err(BindingError::from),
        ),
        Command::Reset { reply, .. } => reply.resolve(Reply::Unit),
        other => {
            let name = other.name();
            if let Some(reply) = other.into_responder() {
                reply.reject(unsupported_call(name, ModelKind::Speech));
            }
        }
    }
}

/// Publishes `description` as the model's `info()`, with `device`.
fn publish_info(info: &Arc<Mutex<Value>>, description: &ModelInfo) {
    let mut value = serde_json::to_value(description).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut value {
        let device = if description.kernels == "gpu" {
            "gpu"
        } else {
            "cpu"
        };
        map.insert("device".to_owned(), json!(device));
    }
    if let Ok(mut info) = info.lock() {
        *info = value;
    }
}

/// Runs commands until every JavaScript object of the model is released.
async fn serve<B: Backend + 'static>(
    core: Rc<Core<B>>,
    mut receiver: mpsc::UnboundedReceiver<Command>,
) {
    while let Some(command) = receiver.recv().await {
        let core = Rc::clone(&core);
        tokio::task::spawn_local(async move { core.run(command).await });
    }
}

/// A session's slot: `None` while a call holds it.
type Slot<B> = Rc<RefCell<Option<Session<B>>>>;

/// A model and its sessions, on the model's thread.
struct Core<B: Backend> {
    model: Rc<LanguageModel<B>>,
    /// The checkpoint, read again to merge or remove a merged adapter.
    dir: PathBuf,
    sessions: Sessions<B>,
    info: Arc<Mutex<Value>>,
    /// The persistent prefix KV cache of every session, when on.
    prefix_cache: Option<webslm_models::PrefixCache>,
}

/// Puts a session back into its slot when a call ends, even on error, and
/// publishes its length.
struct Lease<B: Backend> {
    slot: Slot<B>,
    length: Arc<AtomicUsize>,
    session: Option<Session<B>>,
}

impl<B: Backend> Lease<B> {
    fn get(&mut self) -> Result<&mut Session<B>, BindingError> {
        self.session.as_mut().ok_or_else(BindingError::busy)
    }
}

impl<B: Backend> Drop for Lease<B> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            self.length.store(session.len(), Ordering::Relaxed);
            *self.slot.borrow_mut() = Some(session);
        }
    }
}

impl<B: Backend + 'static> Core<B> {
    fn new(model: LanguageModel<B>, dir: PathBuf, info: Arc<Mutex<Value>>) -> Self {
        Self {
            model: Rc::new(model),
            dir,
            sessions: RefCell::new(HashMap::new()),
            info,
            prefix_cache: None,
        }
    }

    /// The model's description (the caller adds what the load decided).
    fn describe(&self) -> ModelInfo {
        let net = &self.model.model;
        let any: &dyn std::any::Any = net.backend();
        let mut info = match any.downcast_ref::<webslm_cpu::CpuBackend>() {
            Some(cpu) => {
                let mut info = ModelInfo::new(
                    &self.model,
                    (
                        cpu.isa().name(),
                        cpu.is_deterministic(),
                        webslm_cpu::num_threads(),
                    ),
                );
                info.activations = cpu.activations().as_str();
                info
            }
            None => {
                let mut info = ModelInfo::new(&self.model, ("gpu", false, 1));
                info.activations = Activations::F32.as_str();
                info
            }
        };
        info.lora = self.model.adapter().map(LoraInfo::from);
        info
    }

    fn set_info(&self, description: &ModelInfo) {
        publish_info(&self.info, description);
    }

    /// Updates the `lora` field of the description.
    fn set_lora(&self, lora: Option<&LoraInfo>) {
        if let Ok(mut info) = self.info.lock()
            && let Value::Object(map) = &mut *info
        {
            match lora.and_then(|l| serde_json::to_value(l).ok()) {
                Some(value) => map.insert("lora".to_owned(), value),
                None => map.remove("lora"),
            };
        }
    }

    fn insert_session(&self, id: u32, length: Arc<AtomicUsize>) -> Result<(), BindingError> {
        let mut session = Session::new(Rc::clone(&self.model))?;
        session.set_prefix_cache(self.prefix_cache.clone());
        self.sessions
            .borrow_mut()
            .insert(id, (Rc::new(RefCell::new(Some(session))), length));
        Ok(())
    }

    fn lease(&self, id: u32) -> Result<Lease<B>, BindingError> {
        let sessions = self.sessions.borrow();
        let (slot, length) = sessions
            .get(&id)
            .ok_or_else(|| BindingError::new(DISPOSED, "this session was disposed"))?;
        let session = slot.borrow_mut().take().ok_or_else(BindingError::busy)?;
        Ok(Lease {
            slot: Rc::clone(slot),
            length: Arc::clone(length),
            session: Some(session),
        })
    }

    async fn run(&self, command: Command) {
        match command {
            Command::Generate {
                session,
                input,
                options_json,
                on_delta,
                on_prefill,
                cancel,
                reply,
            } => {
                let result = self
                    .generate(session, input, &options_json, on_delta, on_prefill, cancel)
                    .await;
                reply.settle(result);
            }
            Command::ApplyAdapter {
                dir,
                options_json,
                reply,
            } => reply.settle(self.apply_adapter(&dir, &options_json).await),
            Command::RemoveAdapter { reply } => reply.settle(self.remove_adapter().await),
            Command::CreateSession { session, reply } => {
                let created = self.insert_session(session.id, Arc::clone(&session.length));
                reply.settle(created.map(|()| Reply::Session(session)));
            }
            Command::Fork {
                from,
                session,
                reply,
            } => reply.settle(self.fork(from, session)),
            Command::DisposeSession { session } => {
                self.sessions.borrow_mut().remove(&session);
            }
            Command::ScoreContinuations {
                session,
                prefix,
                continuations_json,
                reply,
            } => {
                let result = async {
                    let mut lease = self.lease(session)?;
                    let continuations: Vec<Vec<u32>> = serde_json::from_str(&continuations_json)
                        .map_err(|e| {
                            BindingError::invalid_argument(format!("invalid continuations: {e}"))
                        })?;
                    let scores = lease
                        .get()?
                        .score_continuations(&prefix, &continuations)
                        .await?;
                    Ok(Reply::Floats(scores))
                }
                .await;
                reply.settle(result);
            }
            Command::ShiftContext {
                session,
                keep,
                drop,
                reply,
            } => {
                let result = async {
                    let mut lease = self.lease(session)?;
                    let session = lease.get()?;
                    session.shift_context(keep, drop).await?;
                    Ok(Reply::Number(session.len() as f64))
                }
                .await;
                reply.settle(result);
            }
            Command::Forward {
                session,
                ids,
                options_json,
                reply,
            } => reply.settle(self.forward(session, &ids, &options_json).await),
            Command::Truncate {
                session,
                len,
                reply,
            } => {
                let result = self.lease(session).and_then(|mut lease| {
                    let session = lease.get()?;
                    session.truncate(len)?;
                    Ok(Reply::Number(session.len() as f64))
                });
                reply.settle(result);
            }
            Command::Reset { session, reply } => {
                let result = self.lease(session).and_then(|mut lease| {
                    lease.get()?.reset();
                    Ok(Reply::Unit)
                });
                reply.settle(result);
            }
            Command::Tokenize {
                text,
                add_special_tokens,
                reply,
            } => reply.settle(
                self.model
                    .tokenizer
                    .encode(&text, add_special_tokens)
                    .map(Reply::Ids)
                    .map_err(BindingError::from),
            ),
            Command::Detokenize {
                ids,
                skip_special_tokens,
                reply,
            } => reply.settle(
                self.model
                    .tokenizer
                    .decode(&ids, skip_special_tokens)
                    .map(Reply::Text)
                    .map_err(BindingError::from),
            ),
            Command::RenderChat {
                messages_json,
                kwargs_json,
                reply,
            } => {
                let result = (|| {
                    let messages = parse_messages(&messages_json)?;
                    let kwargs = parse_kwargs(&kwargs_json)?;
                    Ok(Reply::Text(self.model.render_chat(&messages, &kwargs)?))
                })();
                reply.settle(result);
            }
            Command::Decide {
                request_json,
                options_json,
                reply,
            } => {
                let result = async {
                    let (request, options) =
                        webslm_bindings::decision::parse(&request_json, &options_json)?;
                    let result =
                        webslm_models::decision::decide_lm(self.model.clone(), &request, &options)
                            .await?;
                    Ok(Reply::Json(serde_json::to_value(result).map_err(|e| {
                        BindingError::new(webslm_bindings::error::ENGINE, e.to_string())
                    })?))
                }
                .await;
                reply.settle(result);
            }
            Command::Embed { reply, .. } => reply.reject(wrong_task("embed", false)),
            Command::Transcribe { reply, .. } => {
                reply.reject(unsupported_call("transcribe", ModelKind::Language))
            }
        }
    }

    async fn generate(
        &self,
        session: u32,
        input: Input,
        options_json: &str,
        on_delta: Option<DeltaFn>,
        on_prefill: Option<PrefillFn>,
        cancel: Option<CancelToken>,
    ) -> Result<Reply, BindingError> {
        let mut lease = self.lease(session)?;
        let options = GenerateOptionsJs::parse(options_json)?;
        let mut generate = options.to_generate_options(&self.model.generation_config)?;
        if generate.sampling.seed.is_none() && !generate.sampling.is_greedy() {
            generate.sampling.seed = Some(random_seed());
        }
        let cancel = cancel.unwrap_or_default();
        if cancel.cancelled() {
            return Err(BindingError::new(ABORTED, "the generation was cancelled"));
        }
        let session = lease.get()?;
        let generation = match input {
            Input::Chat(messages_json, media) => {
                let messages = parse_messages(&messages_json)?;
                let media = match media {
                    Some((json, data)) => parse_media(&json, &data)?,
                    None => Vec::new(),
                };
                let media_options = options.media.to_media_options()?;
                session.chat_with_media(&messages, &media, &media_options, generate)
            }
            Input::Text(prompt) => session.complete(
                &prompt,
                options.add_special_tokens.unwrap_or(true),
                generate,
            ),
        }?;
        let mut sink = NativeSink {
            on_delta,
            on_prefill,
            cancel,
        };
        let mut summary = drive(generation, &mut sink).await?;
        summary.length = lease.get()?.len();
        let value =
            serde_json::to_value(&summary).map_err(|e| BindingError::new(ENGINE, e.to_string()))?;
        Ok(Reply::Json(value))
    }

    async fn apply_adapter(
        &self,
        dir: &std::path::Path,
        options_json: &str,
    ) -> Result<Reply, BindingError> {
        let scale = AdapterOptionsJs::parse(options_json)?.scale()?;
        let adapter = LoraAdapter::load(LocalDirSource::new(dir)).await?;
        let report = self
            .model
            .apply_adapter(open_source(&self.dir)?, &adapter, scale)
            .await?;
        let lora = LoraInfo::from(report);
        self.set_lora(Some(&lora));
        Ok(Reply::Json(
            serde_json::to_value(&lora).map_err(|e| BindingError::new(ENGINE, e.to_string()))?,
        ))
    }

    async fn remove_adapter(&self) -> Result<Reply, BindingError> {
        let removed = self.model.remove_adapter(open_source(&self.dir)?).await?;
        self.set_lora(None);
        Ok(match removed {
            Some(report) => Reply::Json(
                serde_json::to_value(LoraInfo::from(report))
                    .map_err(|e| BindingError::new(ENGINE, e.to_string()))?,
            ),
            None => Reply::Json(Value::Null),
        })
    }

    fn fork(&self, from: u32, session: NativeSession) -> Result<Reply, BindingError> {
        let mut lease = self.lease(from)?;
        let copy = lease.get()?.fork()?;
        session.length.store(copy.len(), Ordering::Relaxed);
        self.sessions.borrow_mut().insert(
            session.id,
            (
                Rc::new(RefCell::new(Some(copy))),
                Arc::clone(&session.length),
            ),
        );
        Ok(Reply::Session(session))
    }

    async fn forward(
        &self,
        session: u32,
        ids: &[u32],
        options_json: &str,
    ) -> Result<Reply, BindingError> {
        let mut lease = self.lease(session)?;
        let options = ForwardOptionsJs::parse(options_json)?
            .to_forward_options(Logits::Last, self.model.model.layers().len())?;
        let session = lease.get()?;
        check_room(session, ids.len())?;
        let output = session.score(ids, &options).await?;
        Ok(Reply::Forward(ForwardReply {
            logits: output.logits,
            hidden: output.hidden_states.into_iter().collect(),
            positions: ids.len(),
            vocab_size: self.model.model.vocab_size(),
            hidden_size: self.model.model.hidden_size(),
            length: session.len(),
        }))
    }
}

/// Streams a generation to the JavaScript callbacks.
struct NativeSink {
    on_delta: Option<DeltaFn>,
    on_prefill: Option<PrefillFn>,
    cancel: CancelToken,
}

impl GenerationSink for NativeSink {
    type Error = BindingError;

    fn wants_prefill(&self) -> bool {
        // The prompt always runs in pieces, so that cancelling stops a long
        // prefill (and its results match the WebAssembly engine's, which
        // runs it the same way).
        true
    }

    async fn prefill(&mut self, done: usize, total: usize) -> Result<bool, BindingError> {
        if let Some(on_prefill) = &self.on_prefill {
            on_prefill.call(
                FnArgs::from((done as u32, total as u32)),
                ThreadsafeFunctionCallMode::NonBlocking,
            );
        }
        tokio::task::yield_now().await;
        Ok(!self.cancel.cancelled())
    }

    async fn token(&mut self, step: &Step) -> Result<bool, BindingError> {
        if let Some(on_delta) = &self.on_delta {
            on_delta.call(
                DeltaEvent {
                    text: step.text.clone(),
                    token: step.token,
                    info: step_info(step),
                },
                ThreadsafeFunctionCallMode::NonBlocking,
            );
        }
        // Let the other calls on this model run between two tokens.
        tokio::task::yield_now().await;
        Ok(!self.cancel.cancelled())
    }
}

/// The third argument of `onDelta`: `null`, or `{ logprob?, topLogprobs?:
/// [id, logprob][], forced? }`.
fn step_info(step: &Step) -> Option<Value> {
    if step.logprob.is_none() && !step.forced {
        return None;
    }
    let mut info = serde_json::Map::new();
    if let Some(logprob) = step.logprob {
        info.insert("logprob".to_owned(), json!(logprob));
        let top: Vec<Value> = step
            .top_logprobs
            .iter()
            .map(|t| json!([t.token, t.logprob]))
            .collect();
        info.insert("topLogprobs".to_owned(), Value::Array(top));
    }
    if step.forced {
        info.insert("forced".to_owned(), Value::Bool(true));
    }
    Some(Value::Object(info))
}

/// A sampling seed from the clock and the process's hasher keys.
fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    if let Ok(elapsed) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        hasher.write_u128(elapsed.as_nanos());
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_models::AdapterMode;

    #[test]
    fn prefix_cache_settings_pick_the_store() {
        use webslm_native::prefix::{DEFAULT_DISK_BYTES, DEFAULT_MEMORY_BYTES, StoreSpec};
        assert_eq!(prefix_store(&NativeLoadArgs::default()), None);
        let args = NativeLoadArgs {
            prefix_cache_dir: Some("/cache/prefix-kv".to_owned()),
            ..NativeLoadArgs::default()
        };
        assert_eq!(
            prefix_store(&args),
            Some(StoreSpec::Tiered {
                memory_bytes: DEFAULT_MEMORY_BYTES,
                dir: PathBuf::from("/cache/prefix-kv"),
                disk_bytes: DEFAULT_DISK_BYTES,
            })
        );
        let args = NativeLoadArgs {
            prefix_cache_dir: Some("/p".to_owned()),
            prefix_cache_bytes: Some(1e6),
            prefix_cache_memory_bytes: Some(0.0),
            ..NativeLoadArgs::default()
        };
        assert_eq!(
            prefix_store(&args),
            Some(StoreSpec::Disk {
                dir: PathBuf::from("/p"),
                max_bytes: 1_000_000,
            })
        );
    }

    #[test]
    fn load_requests_come_from_the_wasm_options() {
        let (request, threads) = load_request(
            "/models/smol",
            r#"{"format":"q4","device":"gpu","contextLength":256,"adapterScale":0.5,"adapterMode":"merged"}"#,
            NativeLoadArgs {
                adapter_dir: Some("/adapters/a".to_owned()),
                weight_cache_dir: Some("/models/smol/quantized".to_owned()),
                weight_cache_key: Some("org/smol@abc".to_owned()),
                threads: Some(3),
                ..NativeLoadArgs::default()
            },
        )
        .unwrap();
        assert_eq!(request.dir, PathBuf::from("/models/smol"));
        assert_eq!(request.format, Quant::Format(webslm_core::WeightFormat::Q4));
        assert_eq!(request.device, Device::Gpu);
        assert_eq!(request.context_length, Some(256));
        let adapter = request.adapter.unwrap();
        assert_eq!(adapter.scale, 0.5);
        assert_eq!(adapter.mode, AdapterMode::Merged);
        assert_eq!(request.quantized_dir.unwrap().key, "org/smol@abc");
        assert_eq!(threads, Some(3));

        let (request, _) =
            load_request("/m", r#"{"device":"webgpu"}"#, NativeLoadArgs::default()).unwrap();
        assert_eq!(request.device, Device::Gpu);
        assert!(request.quantized_dir.is_none());
        let (request, _) = load_request(
            "/m",
            r#"{"device":"auto","deterministic":true}"#,
            NativeLoadArgs::default(),
        )
        .unwrap();
        assert_eq!(request.device, Device::Auto);
        assert!(request.deterministic);
        let error =
            load_request("/m", r#"{"device":"tpu"}"#, NativeLoadArgs::default()).unwrap_err();
        assert_eq!(error.code, webslm_bindings::error::INVALID_ARGUMENT);
    }

    #[test]
    fn load_errors_keep_their_codes() {
        assert_eq!(
            load_error(LoadError::NoGpu("none".to_owned())).code,
            UNSUPPORTED_DEVICE
        );
        assert_eq!(
            load_error(LoadError::Model(webslm_models::ModelError::NoChatTemplate)).code,
            webslm_bindings::error::NO_CHAT_TEMPLATE
        );
        let oom = webslm_models::ModelError::InsufficientMemory {
            backend: "webgpu",
            needed: 2,
            available: 1,
            message: "too big".to_owned(),
        };
        assert_eq!(
            load_error(LoadError::Model(oom)).code,
            webslm_bindings::error::GPU_OUT_OF_MEMORY
        );
    }

    #[test]
    fn weight_cache_outcomes() {
        let hit = QuantizedOutcome::Reused {
            weights: 3,
            bytes: 10,
            misses: 0,
        };
        assert_eq!(weight_cache_outcome(Some(&hit), None).status, "hit");
        let written = QuantizedOutcome::Written {
            weights: 3,
            bytes: 10,
            path: PathBuf::from("x"),
        };
        let outcome = weight_cache_outcome(Some(&written), None);
        assert_eq!((outcome.status, outcome.bytes), ("written", 10));
        assert_eq!(
            weight_cache_outcome(Some(&written), Some(&"disk full".to_owned())).status,
            "failed"
        );
        assert_eq!(weight_cache_outcome(None, None).status, "unused");
    }

    #[test]
    fn token_info_is_null_unless_asked() {
        let step = Step {
            token: 5,
            text: "a".to_owned(),
            text_offset: 0,
            finish: None,
            logprob: None,
            top_logprobs: Vec::new(),
            forced: false,
        };
        assert_eq!(step_info(&step), None);
        let forced = Step {
            forced: true,
            ..step.clone()
        };
        assert_eq!(step_info(&forced), Some(json!({ "forced": true })));
        let with_logprob = Step {
            logprob: Some(-0.5),
            ..step
        };
        assert_eq!(
            step_info(&with_logprob),
            Some(json!({ "logprob": -0.5, "topLogprobs": [] }))
        );
    }

    #[test]
    fn cancel_tokens_are_shared() {
        let token = CancelToken::new();
        let copy = token.clone();
        assert!(!copy.cancelled());
        token.cancel();
        assert!(copy.cancelled());
    }
}
