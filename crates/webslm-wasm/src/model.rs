//! Loaded models and sessions exposed to JavaScript.
//!
//! One wasm instance can hold any number of [`WasmModel`]s, and each model
//! any number of [`WasmSession`]s (independent KV caches over shared
//! weights). Calls that run the network return promises; a session runs one
//! call at a time and rejects concurrent calls with code `"BUSY"`.
//!
//! A model runs on the CPU backend or on WebGPU (`device` load option); the
//! rest of the bindings are the same code for both, generic over the
//! backend.
//!
//! A PEFT LoRA adapter can be applied at load or later, swapped or removed
//! (`applyAdapter`, `removeAdapter`), unmerged (the default) or merged
//! (`adapterMode`). The model keeps its base source: merging an adapter and
//! removing a merged one read the affected base matrices again.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use js_sys::{Float32Array, Function, Object, Promise, Reflect};
use serde::Serialize;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;
use webslm_core::LoraAdapter;
use webslm_core::checkpoint::Checkpoint;
use webslm_cpu::CpuBackend;
use webslm_gpu::GpuBackend;
use webslm_models::{
    AdapterOptions, AdapterReport, FinishReason, ForwardOutput, LanguageModel, Logits, Session,
    Step,
};
use webslm_ops::{Activations, Backend};

use crate::error::{BindingError, is_gpu_failure};
use crate::options::{
    AdapterOptionsJs, Device, ForwardOptionsJs, GenerateOptionsJs, LoadOptionsJs, parse_kwargs,
    parse_messages,
};
use crate::source::{JsSource, await_value};
use crate::weight_cache::{JsWeightCache, WeightCacheOutcome};

/// Models with more parameters than this run on WebGPU under
/// `device: "auto"` (when an adapter exists); smaller ones decode about as
/// fast on the CPU, without the GPU's per-step latency.
pub const AUTO_GPU_MIN_PARAMETERS: u64 = 100_000_000;

/// A loaded network on one of the backends.
#[derive(Clone)]
enum Engine {
    Cpu(Rc<LanguageModel<CpuBackend>>),
    Gpu(Rc<LanguageModel<GpuBackend>>),
}

/// Runs `$body` with `$lm` bound to the model, whatever its backend.
macro_rules! with_lm {
    ($engine:expr, $lm:ident => $body:expr) => {
        match $engine {
            Engine::Cpu($lm) => $body,
            Engine::Gpu($lm) => $body,
        }
    };
}

/// A loaded checkpoint, with a default session used by `chat` and
/// `generate`.
#[wasm_bindgen]
pub struct WasmModel {
    model: Engine,
    /// Why the requested device was not used, when it was not.
    device_note: Option<String>,
    /// The GPU adapter, when running on WebGPU.
    adapter: Option<String>,
    /// The checkpoint the model was loaded from, read again to merge or
    /// remove a merged LoRA adapter.
    source: JsSource,
    default_session: WasmSession,
    /// What the load did with the converted-weight cache.
    weight_cache: WeightCacheOutcome,
}

/// Total number of values in the checkpoint's tensors.
async fn count_parameters(source: &JsSource) -> Result<u64, BindingError> {
    let checkpoint = Checkpoint::open(source).await?;
    let names: Vec<&str> = checkpoint.tensor_names().collect();
    Ok(names
        .iter()
        .filter_map(|n| checkpoint.tensor(n))
        .map(|t| t.num_elements() as u64)
        .sum())
}

#[wasm_bindgen]
impl WasmModel {
    /// Loads a checkpoint from `source`. `options_json` is a JSON object:
    /// `{ format?: "q8" | "q4" | "q4_0" | "f32" | "f16" | "bf16",
    /// contextLength?: number, deterministic?: boolean,
    /// activations?: "quantized" | "f32", device?: "cpu" | "webgpu" | "auto",
    /// adapterScale?: number, adapterMode?: "unmerged" | "merged" }`.
    ///
    /// `device` defaults to `"cpu"`. `"auto"` picks WebGPU when an adapter
    /// is available and the model has more than
    /// [`AUTO_GPU_MIN_PARAMETERS`] parameters. When WebGPU is wanted but
    /// the device cannot be created, the model loads on the CPU and
    /// `info().deviceNote` says why. `deterministic` runs on the CPU: GPU
    /// results depend on the adapter.
    ///
    /// `lora`, when given, serves a PEFT LoRA adapter (`adapter_config.json`
    /// and `adapter_model.safetensors`) applied at load, at `adapterScale`
    /// (default 1), in `adapterMode` (default `"unmerged"`: its delta is
    /// added in f32 beside the weights; `"merged"` merges it into the
    /// weights as they load).
    ///
    /// `weightCache`, when given, keeps the converted (block-quantized)
    /// weights: a valid stored file serves them instead of converting the
    /// checkpoint, else they are written to it as they are converted;
    /// `info().weightCache` says which (see [`WeightCacheOutcome`]).
    pub async fn load(
        source: JsSource,
        options_json: String,
        lora: Option<JsSource>,
        weight_cache: Option<JsWeightCache>,
    ) -> Result<WasmModel, JsValue> {
        let parsed = LoadOptionsJs::parse(&options_json)?;
        let mut options = parsed.to_load_options()?;
        if let Some(cache) = &weight_cache {
            options.weight_cache = cache.open(options.weight_format).await;
        }
        if let Some(lora) = &lora {
            let adapter = LoraAdapter::load(lora).await.map_err(BindingError::from)?;
            options.adapter =
                Some(AdapterOptions::new(adapter).with_scale(parsed.adapter_scale()?));
        }
        let device = parsed.device()?;
        let mut device_note = None;
        let use_gpu = match device {
            Device::Cpu => false,
            _ if options.deterministic => {
                device_note = Some("deterministic mode runs on the CPU".to_owned());
                false
            }
            Device::WebGpu => true,
            Device::Auto => {
                let parameters = count_parameters(&source).await?;
                if parameters > AUTO_GPU_MIN_PARAMETERS {
                    true
                } else {
                    device_note = Some(format!(
                        "auto: {parameters} parameters, at most {AUTO_GPU_MIN_PARAMETERS} run on the CPU"
                    ));
                    false
                }
            }
        };
        let mut adapter = None;
        let load_cpu = || async {
            Ok::<_, BindingError>(Engine::Cpu(Rc::new(
                LanguageModel::load(&source, CpuBackend, &options)
                    .await
                    .map_err(BindingError::from)?,
            )))
        };
        let model = if use_gpu {
            match GpuBackend::new().await {
                Ok(gpu) => {
                    let info = gpu.adapter_info();
                    // Browsers often hide the adapter's name.
                    let name = (!info.name.is_empty()).then(|| info.name.clone());
                    match LanguageModel::load(&source, gpu, &options).await {
                        Ok(lm) => {
                            adapter = name;
                            Engine::Gpu(Rc::new(lm))
                        }
                        // `auto` falls back to the CPU when the model does
                        // not fit in GPU memory or the device fails;
                        // `webgpu` reports it.
                        Err(e) => {
                            let error = BindingError::from(e);
                            if device != Device::Auto || !is_gpu_failure(error.code) {
                                return Err(error.into());
                            }
                            device_note = Some(format!(
                                "auto: WebGPU could not hold the model ({}); running on the CPU",
                                error.message
                            ));
                            load_cpu().await?
                        }
                    }
                }
                Err(e) => {
                    device_note = Some(format!("WebGPU unavailable ({e}); running on the CPU"));
                    load_cpu().await?
                }
            }
        } else {
            load_cpu().await?
        };
        let weight_cache = match &weight_cache {
            Some(cache) => cache.finish(options.weight_format).await,
            None => WeightCacheOutcome::default(),
        };
        let default_session = WasmSession::new(model.clone())?;
        Ok(WasmModel {
            model,
            device_note,
            adapter,
            source,
            default_session,
            weight_cache,
        })
    }

    /// Applies a PEFT LoRA adapter served by `lora` (in the model's
    /// `adapterMode`), replacing the adapter applied before (if any). `options_json`:
    /// `{ scale?: number }` (default 1). Resolves to the adapter's
    /// description (see [`LoraInfo`]); rejects with `INVALID_ADAPTER`,
    /// leaving the model unchanged, when the adapter does not fit the
    /// model. Sessions start over at their next call.
    #[wasm_bindgen(js_name = applyAdapter)]
    pub fn apply_adapter(&self, lora: JsSource, options_json: String) -> Promise {
        let model = self.model.clone();
        let source = self.source.clone();
        future_to_promise(async move {
            let scale = AdapterOptionsJs::parse(&options_json)?.scale()?;
            let adapter = LoraAdapter::load(&lora).await.map_err(BindingError::from)?;
            let report = with_lm!(&model, lm => lm.apply_adapter(&source, &adapter, scale).await)
                .map_err(BindingError::from)?;
            Ok(LoraInfo::from(report).to_js()?)
        })
    }

    /// Removes the adapter, restoring the base weights exactly. Resolves to
    /// the description of the adapter removed, or `null` when there was
    /// none.
    #[wasm_bindgen(js_name = removeAdapter)]
    pub fn remove_adapter(&self) -> Promise {
        let model = self.model.clone();
        let source = self.source.clone();
        future_to_promise(async move {
            let removed = with_lm!(&model, lm => lm.remove_adapter(&source).await)
                .map_err(BindingError::from)?;
            match removed {
                Some(report) => Ok(LoraInfo::from(report).to_js()?),
                None => Ok(JsValue::NULL),
            }
        })
    }

    /// Describes the model; see [`ModelInfo`].
    pub fn info(&self) -> Result<JsValue, JsValue> {
        let mut info = match &self.model {
            Engine::Cpu(lm) => {
                let cpu = lm.model.backend();
                let run = (
                    cpu.isa().name(),
                    cpu.is_deterministic(),
                    webslm_cpu::num_threads(),
                );
                let mut info = ModelInfo::new(lm, run);
                info.activations = cpu.activations().as_str();
                info
            }
            Engine::Gpu(lm) => {
                let mut info = ModelInfo::new(lm, ("webgpu", false, 1));
                info.activations = Activations::F32.as_str();
                info
            }
        };
        info.device_note = self.device_note.clone();
        info.adapter = self.adapter.clone();
        info.lora = with_lm!(&self.model, lm => lm.adapter()).map(LoraInfo::from);
        info.weight_cache = self.weight_cache.clone();
        Ok(info.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
    }

    /// Starts a new, empty session over the same weights.
    #[wasm_bindgen(js_name = createSession)]
    pub fn create_session(&self) -> Result<WasmSession, JsValue> {
        Ok(WasmSession::new(self.model.clone())?)
    }

    /// Answers a conversation in the default session; see
    /// [`WasmSession::chat`].
    pub fn chat(
        &self,
        messages_json: String,
        options_json: String,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        self.default_session
            .chat(messages_json, options_json, on_delta, on_prefill)
    }

    /// Completes raw text in the default session; see
    /// [`WasmSession::generate`].
    pub fn generate(
        &self,
        prompt: String,
        options_json: String,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        self.default_session
            .generate(prompt, options_json, on_delta, on_prefill)
    }

    /// Clears the default session.
    pub fn reset(&self) -> Result<(), JsValue> {
        self.default_session.reset()
    }

    /// Encodes text into token ids.
    pub fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, JsValue> {
        Ok(
            with_lm!(&self.model, lm => lm.tokenizer.encode(text, add_special_tokens))
                .map_err(BindingError::from)?,
        )
    }

    /// Decodes token ids into text.
    pub fn detokenize(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, JsValue> {
        Ok(
            with_lm!(&self.model, lm => lm.tokenizer.decode(ids, skip_special_tokens))
                .map_err(BindingError::from)?,
        )
    }

    /// Renders a conversation (JSON array of `{ role, content }`) with the
    /// chat template, ending with the header of a new assistant turn.
    /// `kwargs_json` holds extra template variables, e.g.
    /// `{"enable_thinking": false}`.
    #[wasm_bindgen(js_name = renderChat)]
    pub fn render_chat(&self, messages_json: &str, kwargs_json: &str) -> Result<String, JsValue> {
        let messages = parse_messages(messages_json)?;
        let kwargs = parse_kwargs(kwargs_json)?;
        Ok(
            with_lm!(&self.model, lm => lm.render_chat(&messages, &kwargs))
                .map_err(BindingError::from)?,
        )
    }
}

/// Summary returned by `WasmModel.info()`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub model_type: String,
    pub architecture: String,
    pub backend: &'static str,
    /// CPU kernel set, e.g. `"relaxed-simd"`, or `"webgpu"`.
    pub kernels: &'static str,
    /// Whether the deterministic kernels run.
    pub deterministic: bool,
    /// Precision of the activations against quantized weights: `"quantized"`
    /// or `"f32"` (WebGPU always multiplies f32 activations).
    pub activations: &'static str,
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
    /// Why the requested device was not used, when it was not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_note: Option<String>,
    /// The GPU adapter (vendor, architecture, name), on WebGPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// The LoRA adapter applied to the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraInfo>,
    /// What the load did with the converted-weight cache.
    pub weight_cache: WeightCacheOutcome,
}

/// A LoRA adapter applied to a model.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoraInfo {
    /// Modules whose weights changed, e.g. `model.layers.0.self_attn.q_proj`.
    pub modules: Vec<String>,
    pub scale: f32,
    /// Largest rank over the modules.
    pub rank: usize,
    /// `base_model_name_or_path` from `adapter_config.json`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    /// `"unmerged"` or `"merged"`.
    pub mode: &'static str,
}

impl From<AdapterReport> for LoraInfo {
    fn from(report: AdapterReport) -> Self {
        Self {
            modules: report.modules,
            scale: report.scale,
            rank: report.rank,
            base_model: report.base_model,
            mode: report.mode.as_str(),
        }
    }
}

impl LoraInfo {
    fn to_js(&self) -> Result<JsValue, BindingError> {
        self.serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(|e| BindingError::new(crate::error::ENGINE, e.to_string()))
    }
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
    /// The summary of `model`; `(kernels, deterministic, threads)` describe
    /// how its backend runs.
    pub fn new<B: Backend>(
        model: &LanguageModel<B>,
        (kernels, deterministic, threads): (&'static str, bool, usize),
    ) -> Self {
        let net = &model.model;
        Self {
            model_type: model.config.model_type.clone(),
            architecture: format!("{:?}", net.architecture()).to_lowercase(),
            backend: net.backend().name(),
            kernels,
            deterministic,
            activations: Activations::Quantized.as_str(),
            threads,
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
            device_note: None,
            weight_cache: WeightCacheOutcome::default(),
            adapter: None,
            lora: None,
        }
    }
}

/// An independent conversation (KV cache) over a model.
#[wasm_bindgen]
pub struct WasmSession {
    inner: SessionInner,
    /// Positions in the cache, kept readable while a call runs.
    length: Rc<Cell<usize>>,
}

enum SessionInner {
    Cpu(Core<CpuBackend>),
    Gpu(Core<GpuBackend>),
}

/// Runs `$body` with `$core` bound to the session's backend-specific core.
macro_rules! with_core {
    ($inner:expr, $core:ident => $body:expr) => {
        match $inner {
            SessionInner::Cpu($core) => $body,
            SessionInner::Gpu($core) => $body,
        }
    };
}

/// A session and its model on one backend.
struct Core<B: Backend> {
    model: Rc<LanguageModel<B>>,
    /// `None` while a call runs: the session is moved into the future.
    slot: Rc<RefCell<Option<Session<B>>>>,
}

/// Puts a session back into its slot when a call ends, even on error.
struct Lease<B: Backend> {
    slot: Rc<RefCell<Option<Session<B>>>>,
    length: Rc<Cell<usize>>,
    session: Option<Session<B>>,
}

impl<B: Backend> Lease<B> {
    fn take(
        slot: &Rc<RefCell<Option<Session<B>>>>,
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
    fn get(&mut self) -> Result<&mut Session<B>, BindingError> {
        self.session.as_mut().ok_or_else(BindingError::busy)
    }
}

impl<B: Backend> Drop for Lease<B> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            self.length.set(session.len());
            *self.slot.borrow_mut() = Some(session);
        }
    }
}

impl WasmSession {
    fn new(model: Engine) -> Result<Self, BindingError> {
        let inner = match model {
            Engine::Cpu(model) => SessionInner::Cpu(Core::new(model)?),
            Engine::Gpu(model) => SessionInner::Gpu(Core::new(model)?),
        };
        Ok(Self {
            inner,
            length: Rc::new(Cell::new(0)),
        })
    }
}

impl<B: Backend + 'static> Core<B> {
    fn new(model: Rc<LanguageModel<B>>) -> Result<Self, BindingError> {
        let session = Session::new(Rc::clone(&model))?;
        Ok(Self {
            model,
            slot: Rc::new(RefCell::new(Some(session))),
        })
    }

    fn lease(&self, length: &Rc<Cell<usize>>) -> Result<Lease<B>, BindingError> {
        Lease::take(&self.slot, length)
    }

    fn run_generation(
        &self,
        length: &Rc<Cell<usize>>,
        input: GenerationInput,
        options_json: String,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        let lease = self.lease(length);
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
            // With a progress callback, the prompt runs in pieces and the
            // callback may stop the generation between them.
            if let Some(on_prefill) = &on_prefill {
                loop {
                    let (before, _) = generation.prefill(0).await.map_err(BindingError::from)?;
                    let (done, total) = generation
                        .prefill(PREFILL_CHUNK)
                        .await
                        .map_err(BindingError::from)?;
                    let verdict = on_prefill.call2(
                        &JsValue::NULL,
                        &JsValue::from_f64(done as f64),
                        &JsValue::from_f64(total as f64),
                    )?;
                    if await_value(verdict).await? == JsValue::FALSE {
                        stopped = true;
                        break;
                    }
                    if done == before || done + 1 >= total {
                        break;
                    }
                }
            }
            while !stopped
                && let Some(step) = generation.next().await.map_err(BindingError::from)?
            {
                tokens.push(step.token);
                text.push_str(&step.text);
                let verdict = on_delta.call3(
                    &JsValue::NULL,
                    &JsValue::from_str(&step.text),
                    &JsValue::from_f64(f64::from(step.token)),
                    &step_info(&step)?,
                )?;
                let verdict = await_value(verdict).await?;
                if verdict == JsValue::FALSE && step.finish.is_none() {
                    stopped = true;
                    text.push_str(&generation.abort());
                    break;
                }
            }
            let stats = generation.stats();
            let finish = if stopped {
                "aborted"
            } else {
                match generation.finish_reason() {
                    Some(FinishReason::StopToken | FinishReason::Complete) => "stop",
                    Some(FinishReason::StopString) => "stop_string",
                    Some(FinishReason::ContextFull) => "context_full",
                    Some(FinishReason::Loop) => "loop",
                    Some(FinishReason::Aborted) => "aborted",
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
                dropped_tokens: stats.dropped_tokens,
                length: lease.get()?.len(),
            };
            Ok(summary.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
        })
    }

    fn fork(&self, length: &Rc<Cell<usize>>) -> Result<Self, BindingError> {
        let mut lease = self.lease(length)?;
        let session = lease.get()?.fork()?;
        Ok(Self {
            model: Rc::clone(&self.model),
            slot: Rc::new(RefCell::new(Some(session))),
        })
    }

    fn score_continuations(
        &self,
        length: &Rc<Cell<usize>>,
        prefix: Vec<u32>,
        continuations_json: String,
    ) -> Promise {
        let lease = self.lease(length);
        future_to_promise(async move {
            let mut lease = lease?;
            let continuations: Vec<Vec<u32>> =
                serde_json::from_str(&continuations_json).map_err(|e| {
                    BindingError::invalid_argument(format!("invalid continuations: {e}"))
                })?;
            let scores = lease
                .get()?
                .score_continuations(&prefix, &continuations)
                .await
                .map_err(BindingError::from)?;
            let out = js_sys::Array::new();
            for values in scores {
                out.push(&Float32Array::from(values.as_slice()));
            }
            Ok(out.into())
        })
    }

    fn shift_context(&self, length: &Rc<Cell<usize>>, keep: usize, drop: usize) -> Promise {
        let lease = self.lease(length);
        future_to_promise(async move {
            let mut lease = lease?;
            let session = lease.get()?;
            session
                .shift_context(keep, drop)
                .await
                .map_err(BindingError::from)?;
            Ok(JsValue::from_f64(session.len() as f64))
        })
    }

    fn run_forward(
        &self,
        length: &Rc<Cell<usize>>,
        ids: Vec<u32>,
        options_json: String,
        default: Logits,
    ) -> Promise {
        let lease = self.lease(length);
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
    dropped_tokens: usize,
    length: usize,
}

/// Prompt tokens run between two calls of the prefill callback.
const PREFILL_CHUNK: usize = 128;

/// The third argument of the token callback: `undefined`, or
/// `{ logprob?, topLogprobs?: [id, logprob][], forced? }`.
fn step_info(step: &Step) -> Result<JsValue, JsValue> {
    if step.logprob.is_none() && !step.forced {
        return Ok(JsValue::UNDEFINED);
    }
    let info = Object::new();
    if let Some(logprob) = step.logprob {
        Reflect::set(
            &info,
            &"logprob".into(),
            &JsValue::from_f64(f64::from(logprob)),
        )?;
        let top = js_sys::Array::new();
        for t in &step.top_logprobs {
            let pair = js_sys::Array::new();
            pair.push(&JsValue::from_f64(f64::from(t.token)));
            pair.push(&JsValue::from_f64(f64::from(t.logprob)));
            top.push(&pair);
        }
        Reflect::set(&info, &"topLogprobs".into(), &top)?;
    }
    if step.forced {
        Reflect::set(&info, &"forced".into(), &JsValue::TRUE)?;
    }
    Ok(info.into())
}

#[wasm_bindgen]
impl WasmSession {
    /// Answers a conversation: `messages_json` is a JSON array of
    /// `{ role, content }`, `options_json` a JSON object of generation
    /// options (`maxTokens`, `temperature`, `topK`, `topP`, `minP`,
    /// `repetitionPenalty`, `seed`, `stop`, `templateKwargs`,
    /// `ignoreStopTokens`). Turns already in the cache are not recomputed.
    ///
    /// Generation controls: `presencePenalty`, `frequencyPenalty`,
    /// `stopTokenIds`, `logprobs` (number of alternatives), `json`, `schema`,
    /// `thinkingBudget`, `loopDetection`, `contextShift`.
    ///
    /// `on_delta(text, tokenId, info)` runs after every token; `info` is
    /// `undefined` or `{ logprob, topLogprobs: [id, logprob][], forced }`.
    /// Returning `false` (or a promise resolving to `false`) stops the
    /// generation before the next token. `on_prefill(done, total)`, when
    /// given, runs after every piece of the prompt (128 tokens) and may stop
    /// it the same way. Resolves to `{ text, tokens, finishReason,
    /// promptTokens, reusedTokens, generatedTokens, droppedTokens, length }`;
    /// `finishReason` is `"stop"`, `"stop_string"`, `"length"`,
    /// `"context_full"`, `"loop"` or `"aborted"`.
    pub fn chat(
        &self,
        messages_json: String,
        options_json: String,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        let input = GenerationInput::Chat(messages_json);
        with_core!(&self.inner, core => core.run_generation(&self.length, input, options_json, on_delta, on_prefill))
    }

    /// Completes raw text, without the chat template (`addSpecialTokens`
    /// in the options, default `true`, adds the tokenizer's BOS). Same
    /// callback and result as [`WasmSession::chat`].
    pub fn generate(
        &self,
        prompt: String,
        options_json: String,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        let input = GenerationInput::Text(prompt);
        with_core!(&self.inner, core => core.run_generation(&self.length, input, options_json, on_delta, on_prefill))
    }

    /// A new session holding a copy of this one's cache, to continue it in
    /// several directions without recomputing it. Fails on backends that
    /// cannot copy caches.
    pub fn fork(&self) -> Result<WasmSession, JsValue> {
        let length = Rc::new(Cell::new(self.length.get()));
        let inner = match &self.inner {
            SessionInner::Cpu(core) => SessionInner::Cpu(core.fork(&self.length)?),
            SessionInner::Gpu(core) => SessionInner::Gpu(core.fork(&self.length)?),
        };
        Ok(WasmSession { inner, length })
    }

    /// Log-probabilities of several continuations of one prefix, the prefix
    /// computed once. `continuations_json` is a JSON array of token-id
    /// arrays. Resolves to an array of `Float32Array`, one log-probability
    /// per continuation token; the session then holds the prefix.
    #[wasm_bindgen(js_name = scoreContinuations)]
    pub fn score_continuations(&self, prefix: Vec<u32>, continuations_json: String) -> Promise {
        with_core!(&self.inner, core => core.score_continuations(&self.length, prefix, continuations_json))
    }

    /// Context shift: drops `drop` cached positions after the first `keep`
    /// and recomputes the rest. Resolves to the new length.
    #[wasm_bindgen(js_name = shiftContext)]
    pub fn shift_context(&self, keep: usize, drop: usize) -> Promise {
        with_core!(&self.inner, core => core.shift_context(&self.length, keep, drop))
    }

    /// Positions run through the network since the session was created
    /// (what prefix reuse and forking save).
    #[wasm_bindgen(getter)]
    pub fn computed(&self) -> Result<usize, JsValue> {
        Ok(with_core!(&self.inner, core => core
            .slot
            .borrow()
            .as_ref()
            .map(|s| s.state().computed()))
        .ok_or_else(BindingError::busy)?)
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
        with_core!(&self.inner, core => core.run_forward(&self.length, ids, options_json, Logits::Last))
    }

    /// One decode step with a token chosen by the caller. `options_json`:
    /// `{ logits?: boolean, hiddenStates?: number[] }` (logits by default).
    pub fn step(&self, id: u32, options_json: String) -> Promise {
        with_core!(&self.inner, core => core.run_forward(&self.length, vec![id], options_json, Logits::Last))
    }

    /// Number of positions in the cache.
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.length.get()
    }

    /// Largest number of positions the cache holds.
    #[wasm_bindgen(getter)]
    pub fn capacity(&self) -> Result<usize, JsValue> {
        Ok(with_core!(&self.inner, core => core
            .slot
            .borrow()
            .as_ref()
            .map(|s| s.state().capacity()))
        .ok_or_else(BindingError::busy)?)
    }

    /// The token ids in the cache.
    pub fn tokens(&self) -> Result<Vec<u32>, JsValue> {
        Ok(with_core!(&self.inner, core => core
            .slot
            .borrow()
            .as_ref()
            .map(|s| s.state().tokens().to_vec()))
        .ok_or_else(BindingError::busy)?)
    }

    /// Keeps the first `len` positions. Models with recurrent layers (LFM2
    /// and LFM3 convolutions, Qwen3.5 Gated DeltaNet, sliding-window ring
    /// buffers) recompute their state for those positions (a prefill of
    /// `len` tokens).
    pub fn truncate(&self, len: usize) -> Result<(), JsValue> {
        with_core!(&self.inner, core => {
            let mut lease = core.lease(&self.length)?;
            lease.get()?.truncate(len).map_err(BindingError::from)?;
        });
        Ok(())
    }

    /// Empties the cache.
    pub fn reset(&self) -> Result<(), JsValue> {
        with_core!(&self.inner, core => {
            let mut lease = core.lease(&self.length)?;
            lease.get()?.reset();
        });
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
