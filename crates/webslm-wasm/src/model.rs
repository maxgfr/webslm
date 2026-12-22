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
//!
//! An encoder checkpoint (BERT, ModernBERT, model2vec: see
//! `webslm_models::supported_encoder_types`) loads through the same
//! [`WasmModel::load`] and answers [`WasmModel::embed`]; the calls of
//! language models reject on it with `UNSUPPORTED_TASK`, and `embed`
//! rejects the same way on a language model. A speech recognition
//! checkpoint (Whisper) answers [`WasmModel::transcribe`] the same way.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use js_sys::{Float32Array, Function, Object, Promise, Reflect};
use serde::Serialize;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;
use webslm_bindings::generation::check_room;
use webslm_bindings::options::{EmbedOptionsJs, parse_texts};
use webslm_bindings::speech::{TranscribeOptionsJs, decode_audio_file};
use webslm_bindings::{
    GenerationSink, ModelKind, drive, model_kind, parse_media, unsupported_call, wrong_task,
};
use webslm_core::LoraAdapter;
use webslm_core::checkpoint::Checkpoint;
use webslm_cpu::CpuBackend;
use webslm_gpu::GpuBackend;
use webslm_models::{
    AdapterOptions, EncoderModel, ForwardOutput, LanguageModel, LoadOptions, Logits, PrefixCache,
    Session, SpeechModel, Step,
};
use webslm_ops::{Activations, Backend};

pub use webslm_bindings::AUTO_GPU_MIN_PARAMETERS;
pub use webslm_bindings::info::{
    FileInfo, GenerationConfigInfo, LoraInfo, ModelInfo, TokenizerInfo,
};

use crate::error::{BindingError, is_gpu_failure};
use crate::options::{
    AdapterOptionsJs, Device, ForwardOptionsJs, GenerateOptionsJs, LoadOptionsJs, parse_kwargs,
    parse_messages,
};
use crate::source::{JsSource, ModelSource, await_value};
use crate::weight_cache::{JsWeightCache, WeightCacheOutcome};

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

/// A loaded encoder on one of the backends.
#[derive(Clone)]
enum EncoderEngine {
    Cpu(Rc<EncoderModel<CpuBackend>>),
    Gpu(Rc<EncoderModel<GpuBackend>>),
}

/// Runs `$body` with `$enc` bound to the encoder, whatever its backend.
macro_rules! with_encoder {
    ($engine:expr, $enc:ident => $body:expr) => {
        match $engine {
            EncoderEngine::Cpu($enc) => $body,
            EncoderEngine::Gpu($enc) => $body,
        }
    };
}

/// A loaded speech model on one of the backends.
#[derive(Clone)]
enum SpeechEngine {
    Cpu(Rc<SpeechModel<CpuBackend>>),
    Gpu(Rc<SpeechModel<GpuBackend>>),
}

/// Runs `$body` with `$m` bound to the speech model, whatever its backend.
macro_rules! with_speech {
    ($engine:expr, $m:ident => $body:expr) => {
        match $engine {
            SpeechEngine::Cpu($m) => $body,
            SpeechEngine::Gpu($m) => $body,
        }
    };
}

/// The prefix KV cache of a model, shared by its sessions (`None`: off).
type SharedPrefixCache = Rc<RefCell<Option<PrefixCache>>>;

/// What a [`WasmModel`] holds: a language model and its default session,
/// an encoder or a speech model.
enum Kind {
    Language {
        model: Engine,
        default_session: WasmSession,
        prefix_cache: SharedPrefixCache,
    },
    Encoder(EncoderEngine),
    Speech(SpeechEngine),
}

/// A loaded checkpoint, with a default session used by `chat` and
/// `generate` (language models), or an encoder answering `embed`.
#[wasm_bindgen]
pub struct WasmModel {
    kind: Kind,
    /// Why the requested device was not used, when it was not.
    device_note: Option<String>,
    /// The GPU adapter, when running on WebGPU.
    adapter: Option<String>,
    /// The checkpoint the model was loaded from, read again to merge or
    /// remove a merged LoRA adapter.
    source: ModelSource,
    /// What the load did with the converted-weight cache.
    weight_cache: WeightCacheOutcome,
}

/// A rejected promise.
fn reject(error: BindingError) -> Promise {
    Promise::reject(&JsValue::from(error))
}

/// The WebGPU backend a model that is not a language model (an encoder, a
/// speech model) runs on, if any: the CPU unless asked otherwise, `auto`
/// keeping models up to [`AUTO_GPU_MIN_PARAMETERS`] parameters on the CPU.
/// Returns the backend and the device note.
async fn auxiliary_gpu(
    source: &ModelSource,
    options: &LoadOptions,
    device: Device,
) -> Result<(Option<GpuBackend>, Option<String>), BindingError> {
    let use_gpu = match device {
        Device::Cpu => false,
        _ if options.deterministic => {
            return Ok((None, Some("deterministic mode runs on the CPU".to_owned())));
        }
        Device::WebGpu => true,
        Device::Auto => {
            let parameters = count_parameters(source).await?;
            if parameters <= AUTO_GPU_MIN_PARAMETERS {
                let note = format!(
                    "auto: {parameters} parameters, at most {AUTO_GPU_MIN_PARAMETERS} run on the CPU"
                );
                return Ok((None, Some(note)));
            }
            true
        }
    };
    if !use_gpu {
        return Ok((None, None));
    }
    match GpuBackend::new().await {
        Ok(gpu) => Ok((Some(gpu), None)),
        Err(e) => Ok((
            None,
            Some(format!("WebGPU unavailable ({e}); running on the CPU")),
        )),
    }
}

/// The note of a GPU load that failed under `auto` (`None`: the error is
/// returned as is).
fn gpu_fallback(error: &BindingError, device: Device) -> Option<String> {
    (device == Device::Auto && is_gpu_failure(error.code)).then(|| {
        format!(
            "auto: WebGPU could not hold the model ({}); running on the CPU",
            error.message
        )
    })
}

/// The adapter name of a GPU backend, when it has one.
fn adapter_name(gpu: &GpuBackend) -> Option<String> {
    let info = gpu.adapter_info();
    (!info.name.is_empty()).then(|| info.name.clone())
}

/// Loads the encoder of `source` on the requested device (see
/// [`auxiliary_gpu`]), falling back to the CPU under `auto` as language
/// models do. Returns the encoder, the device note and the GPU adapter's
/// name.
async fn load_encoder(
    source: &ModelSource,
    options: &LoadOptions,
    device: Device,
) -> Result<(EncoderEngine, Option<String>, Option<String>), BindingError> {
    let load_cpu = || async {
        Ok::<_, BindingError>(EncoderEngine::Cpu(Rc::new(
            EncoderModel::load(source, CpuBackend, options).await?,
        )))
    };
    let (gpu, note) = auxiliary_gpu(source, options, device).await?;
    let Some(gpu) = gpu else {
        return Ok((load_cpu().await?, note, None));
    };
    let name = adapter_name(&gpu);
    match EncoderModel::load(source, gpu, options).await {
        Ok(model) => Ok((EncoderEngine::Gpu(Rc::new(model)), note, name)),
        Err(e) => {
            let error = BindingError::from(e);
            let note = gpu_fallback(&error, device).ok_or(error)?;
            Ok((load_cpu().await?, Some(note), None))
        }
    }
}

/// Loads the speech model of `source` as [`load_encoder`] loads an
/// encoder.
async fn load_speech(
    source: &ModelSource,
    options: &LoadOptions,
    device: Device,
) -> Result<(SpeechEngine, Option<String>, Option<String>), BindingError> {
    let load_cpu = || async {
        Ok::<_, BindingError>(SpeechEngine::Cpu(Rc::new(
            SpeechModel::load(source, CpuBackend, options).await?,
        )))
    };
    let (gpu, note) = auxiliary_gpu(source, options, device).await?;
    let Some(gpu) = gpu else {
        return Ok((load_cpu().await?, note, None));
    };
    let name = adapter_name(&gpu);
    match SpeechModel::load(source, gpu, options).await {
        Ok(model) => Ok((SpeechEngine::Gpu(Rc::new(model)), note, name)),
        Err(e) => {
            let error = BindingError::from(e);
            let note = gpu_fallback(&error, device).ok_or(error)?;
            Ok((load_cpu().await?, Some(note), None))
        }
    }
}

/// Total number of values in the checkpoint's tensors.
async fn count_parameters(source: &ModelSource) -> Result<u64, BindingError> {
    Ok(Checkpoint::open(source).await?.num_parameters())
}

#[wasm_bindgen]
impl WasmModel {
    /// Loads a checkpoint from `source`. `options_json` is a JSON object:
    /// `{ format?: "q8" | "q4" | "q4_0" | "f32" | "f16" | "bf16",
    /// contextLength?: number, deterministic?: boolean,
    /// activations?: "quantized" | "f32", device?: "cpu" | "webgpu" | "auto",
    /// adapterScale?: number, adapterMode?: "unmerged" | "merged",
    /// vision?: boolean, kvCache?: "f32" | "int8", kvResidual?: number,
    /// kvBudget?: number }` (`vision: false` skips the vision encoder of a
    /// vision-language checkpoint).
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
    ///
    /// `ggufFile` loads that GGUF file of the source (a source listing
    /// GGUF files and no safetensors loads its preferred one). Without
    /// `format`, a pre-quantized checkpoint (a `Q8_0` GGUF file, a
    /// `webslm export` checkpoint) loads in its own format, its blocks
    /// unchanged; weights already in the load format skip `weightCache`.
    ///
    /// An encoder loads in f32 unless `format` says otherwise, and takes
    /// no `lora`.
    pub async fn load(
        source: JsSource,
        options_json: String,
        lora: Option<JsSource>,
        weight_cache: Option<JsWeightCache>,
    ) -> Result<WasmModel, JsValue> {
        crate::install_clock();
        let parsed = LoadOptionsJs::parse(&options_json)?;
        let source = ModelSource::open(source, parsed.gguf_file.as_deref())
            .await
            .map_err(BindingError::from)?;
        let kind = model_kind(&source).await?;
        if kind == ModelKind::Speech {
            if lora.is_some() {
                return Err(BindingError::invalid_argument(
                    "LoRA adapters apply to language models, not speech models",
                )
                .into());
            }
            let mut options = parsed.to_encoder_load_options()?;
            if let Some(cache) = &weight_cache {
                options.weight_cache = cache.open(options.weight_format).await;
            }
            let (model, device_note, adapter) =
                load_speech(&source, &options, parsed.device()?).await?;
            let weight_cache = match &weight_cache {
                Some(cache) => cache.finish(options.weight_format).await,
                None => WeightCacheOutcome::default(),
            };
            return Ok(WasmModel {
                kind: Kind::Speech(model),
                device_note,
                adapter,
                source,
                weight_cache,
            });
        }
        if kind == ModelKind::Encoder {
            if lora.is_some() {
                return Err(BindingError::invalid_argument(
                    "LoRA adapters apply to language models, not encoders",
                )
                .into());
            }
            let mut options = parsed.to_encoder_load_options()?;
            if let Some(cache) = &weight_cache {
                options.weight_cache = cache.open(options.weight_format).await;
            }
            let (encoder, device_note, adapter) =
                load_encoder(&source, &options, parsed.device()?).await?;
            let weight_cache = match &weight_cache {
                Some(cache) => cache.finish(options.weight_format).await,
                None => WeightCacheOutcome::default(),
            };
            return Ok(WasmModel {
                kind: Kind::Encoder(encoder),
                device_note,
                adapter,
                source,
                weight_cache,
            });
        }
        let mut options = parsed.to_load_options()?;
        let prequantized = Checkpoint::open(&source)
            .await
            .map_err(BindingError::from)?
            .prequantized_format();
        if parsed.format.is_none()
            && let Some(format) = prequantized
        {
            options.weight_format = format;
        }
        if let Some(cache) = &weight_cache
            && prequantized != Some(options.weight_format)
        {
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
        let prefix_cache: SharedPrefixCache = Rc::new(RefCell::new(None));
        let default_session = WasmSession::new(model.clone(), Rc::clone(&prefix_cache))?;
        Ok(WasmModel {
            kind: Kind::Language {
                model,
                default_session,
                prefix_cache,
            },
            device_note,
            adapter,
            source,
            weight_cache,
        })
    }

    /// Whether the model is an encoder (it answers `embed`, not `chat`).
    #[wasm_bindgen(getter, js_name = isEncoder)]
    pub fn is_encoder(&self) -> bool {
        matches!(self.kind, Kind::Encoder(_))
    }

    /// Whether the model recognizes speech (it answers `transcribe`).
    #[wasm_bindgen(getter, js_name = isSpeech)]
    pub fn is_speech(&self) -> bool {
        matches!(self.kind, Kind::Speech(_))
    }

    /// The kind of model, for the errors of calls it does not answer.
    fn kind(&self) -> ModelKind {
        match self.kind {
            Kind::Language { .. } => ModelKind::Language,
            Kind::Encoder(_) => ModelKind::Encoder,
            Kind::Speech(_) => ModelKind::Speech,
        }
    }

    /// Transcribes speech with a speech recognition model (Whisper).
    /// `audio` is mono PCM (`Float32Array`, at `sampleRate`, 16 kHz by
    /// default) or the bytes of a WAV file (`Uint8Array`; browsers decode
    /// other formats with `AudioContext` first). `options_json`:
    /// `{ language?: string, task?: "transcribe" | "translate",
    /// maxNewTokens?: number, sampleRate?: number }` (no language: detected).
    /// `on_text(text)` receives the text as it is generated and stops the
    /// transcription by returning `false` (or a promise resolving to
    /// `false`); an empty text between two windows only asks whether to
    /// go on. Resolves to `{ text, language,
    /// duration, segments: [{ id, start, end, text, tokens }], tokens,
    /// stopped }`. Rejects with `UNSUPPORTED_TASK` on other models.
    pub fn transcribe(
        &self,
        audio: JsValue,
        options_json: String,
        on_text: Option<Function>,
    ) -> Promise {
        let model = match &self.kind {
            Kind::Speech(model) => model.clone(),
            _ => return reject(unsupported_call("transcribe", self.kind())),
        };
        future_to_promise(async move {
            let options = TranscribeOptionsJs::parse(&options_json)?;
            let audio = if audio.is_instance_of::<Float32Array>() {
                options.pcm(Float32Array::from(audio).to_vec())?
            } else if audio.is_instance_of::<js_sys::Uint8Array>() {
                decode_audio_file(&js_sys::Uint8Array::from(audio).to_vec())?
            } else {
                return Err(BindingError::invalid_argument(
                    "audio must be a Float32Array of samples or a Uint8Array holding a WAV file",
                )
                .into());
            };
            let mut failure = None;
            let result = with_speech!(&model, m => {
                webslm_bindings::speech::transcribe(m, &audio, &options, async |text: &str| {
                    let Some(f) = &on_text else { return true };
                    let verdict = match f.call1(&JsValue::NULL, &JsValue::from_str(text)) {
                        Ok(verdict) => await_value(verdict).await,
                        Err(e) => Err(e),
                    };
                    match verdict {
                        Ok(verdict) => verdict != JsValue::FALSE,
                        Err(e) => {
                            failure = Some(e);
                            false
                        }
                    }
                })
                .await
            })?;
            if let Some(e) = failure {
                return Err(e);
            }
            Ok(to_js(&result)?)
        })
    }

    /// Embeds texts with an encoder. `texts_json` is a JSON array of
    /// strings; `options_json`: `{ pooling?: "cls" | "mean" | "max" |
    /// "mean_sqrt_len_tokens" | "weightedmean" | "lasttoken", normalize?:
    /// boolean }` (defaults: the model's sentence-transformers settings).
    /// Resolves to `{ data: Float32Array, dimensions: number, tokens:
    /// number[] }`: the vectors one after the other, and the number of
    /// tokens read from each text (texts longer than the model's limit are
    /// cut). Rejects with `UNSUPPORTED_TASK` on a language model.
    pub fn embed(&self, texts_json: String, options_json: String) -> Promise {
        let encoder = match &self.kind {
            Kind::Encoder(encoder) => encoder.clone(),
            Kind::Language { .. } => return reject(wrong_task("embed", false)),
            Kind::Speech(_) => return reject(unsupported_call("embed", ModelKind::Speech)),
        };
        future_to_promise(async move {
            let texts = parse_texts(&texts_json)?;
            let options = EmbedOptionsJs::parse(&options_json)?.to_embed_options()?;
            let embeddings = with_encoder!(&encoder, enc => enc.embed(&texts, &options).await)
                .map_err(BindingError::from)?;
            let out = Object::new();
            let set = |key: &str, value: &JsValue| Reflect::set(&out, &key.into(), value).map(drop);
            set(
                "data",
                &Float32Array::from(embeddings.data.as_slice()).into(),
            )?;
            set("dimensions", &JsValue::from(embeddings.dimensions as u32))?;
            let tokens: Vec<u32> = embeddings.tokens.iter().map(|&n| n as u32).collect();
            set(
                "tokens",
                &js_sys::Uint32Array::from(tokens.as_slice()).into(),
            )?;
            Ok(out.into())
        })
    }

    /// Typed decisions from an encoder head or explicit causal-LM scoring.
    pub fn decide(&self, request_json: String, options_json: String) -> Promise {
        let parsed = webslm_bindings::decision::parse(&request_json, &options_json);
        let (request, options) = match parsed {
            Ok(parsed) => parsed,
            Err(error) => return reject(error),
        };
        match &self.kind {
            Kind::Encoder(encoder) => {
                let encoder = encoder.clone();
                future_to_promise(async move {
                    let result =
                        with_encoder!(&encoder, enc => enc.decide(&request, &options).await)
                            .map_err(BindingError::from)?;
                    Ok(to_js(&result)?)
                })
            }
            Kind::Language { model, .. } => {
                let model = model.clone();
                future_to_promise(async move {
                    let result = with_lm!(&model, lm => webslm_models::decision::decide_lm(lm.clone(), &request, &options).await)
                        .map_err(BindingError::from)?;
                    Ok(to_js(&result)?)
                })
            }
            Kind::Speech(_) => reject(BindingError::invalid_argument(
                "speech models do not support decisions",
            )),
        }
    }

    /// The language model, or `UNSUPPORTED_TASK` for an encoder.
    fn language(&self, call: &str) -> Result<(&Engine, &WasmSession), BindingError> {
        match &self.kind {
            Kind::Language {
                model,
                default_session,
                ..
            } => Ok((model, default_session)),
            Kind::Encoder(_) => Err(wrong_task(call, true)),
            Kind::Speech(_) => Err(unsupported_call(call, ModelKind::Speech)),
        }
    }

    /// Applies a PEFT LoRA adapter served by `lora` (in the model's
    /// `adapterMode`), replacing the adapter applied before (if any). `options_json`:
    /// `{ scale?: number }` (default 1). Resolves to the adapter's
    /// description (see [`LoraInfo`]); rejects with `INVALID_ADAPTER`,
    /// leaving the model unchanged, when the adapter does not fit the
    /// model. Sessions start over at their next call.
    #[wasm_bindgen(js_name = applyAdapter)]
    pub fn apply_adapter(&self, lora: JsSource, options_json: String) -> Promise {
        let model = match self.language("applyAdapter") {
            Ok((model, _)) => model.clone(),
            Err(e) => return reject(e),
        };
        let source = self.source.clone();
        future_to_promise(async move {
            let scale = AdapterOptionsJs::parse(&options_json)?.scale()?;
            let adapter = LoraAdapter::load(&lora).await.map_err(BindingError::from)?;
            let report = with_lm!(&model, lm => lm.apply_adapter(&source, &adapter, scale).await)
                .map_err(BindingError::from)?;
            Ok(to_js(&LoraInfo::from(report))?)
        })
    }

    /// Removes the adapter, restoring the base weights exactly. Resolves to
    /// the description of the adapter removed, or `null` when there was
    /// none.
    #[wasm_bindgen(js_name = removeAdapter)]
    pub fn remove_adapter(&self) -> Promise {
        let model = match self.language("removeAdapter") {
            Ok((model, _)) => model.clone(),
            Err(e) => return reject(e),
        };
        let source = self.source.clone();
        future_to_promise(async move {
            let removed = with_lm!(&model, lm => lm.remove_adapter(&source).await)
                .map_err(BindingError::from)?;
            match removed {
                Some(report) => Ok(to_js(&LoraInfo::from(report))?),
                None => Ok(JsValue::NULL),
            }
        })
    }

    /// Describes the model; see [`ModelInfo`].
    pub fn info(&self) -> Result<JsValue, JsValue> {
        let model = match &self.kind {
            Kind::Language { model, .. } => model,
            Kind::Speech(speech) => {
                let mut info = match speech {
                    SpeechEngine::Cpu(m) => {
                        let cpu = m.backend();
                        let run = (
                            cpu.isa().name(),
                            cpu.is_deterministic(),
                            webslm_cpu::num_threads(),
                        );
                        let mut info = ModelInfo::speech(m, run);
                        info.activations = cpu.activations().as_str();
                        info
                    }
                    SpeechEngine::Gpu(m) => {
                        let mut info = ModelInfo::speech(m, ("webgpu", false, 1));
                        info.activations = Activations::F32.as_str();
                        info
                    }
                };
                info.device_note = self.device_note.clone();
                info.adapter = self.adapter.clone();
                info.weight_cache = self.weight_cache.clone();
                return Ok(to_js(&info)?);
            }
            Kind::Encoder(encoder) => {
                let mut info = match encoder {
                    EncoderEngine::Cpu(enc) => {
                        let cpu = enc.backend();
                        let run = (
                            cpu.isa().name(),
                            cpu.is_deterministic(),
                            webslm_cpu::num_threads(),
                        );
                        let mut info = ModelInfo::encoder(enc, run);
                        info.activations = cpu.activations().as_str();
                        info
                    }
                    EncoderEngine::Gpu(enc) => {
                        let mut info = ModelInfo::encoder(enc, ("webgpu", false, 1));
                        info.activations = Activations::F32.as_str();
                        info
                    }
                };
                info.device_note = self.device_note.clone();
                info.adapter = self.adapter.clone();
                info.weight_cache = self.weight_cache.clone();
                return Ok(to_js(&info)?);
            }
        };
        let mut info = match model {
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
        info.lora = with_lm!(model, lm => lm.adapter()).map(LoraInfo::from);
        info.weight_cache = self.weight_cache.clone();
        Ok(to_js(&info)?)
    }

    /// Starts a new, empty session over the same weights.
    #[wasm_bindgen(js_name = createSession)]
    pub fn create_session(&self) -> Result<WasmSession, JsValue> {
        let (model, _) = self.language("createSession")?;
        let prefix_cache = match &self.kind {
            Kind::Language { prefix_cache, .. } => Rc::clone(prefix_cache),
            _ => Rc::new(RefCell::new(None)),
        };
        Ok(WasmSession::new(model.clone(), prefix_cache)?)
    }

    /// Turns the persistent prefix KV cache on for every session of the
    /// model (`store`: an object with `contains`, `get`, `put`, `remove` and
    /// `clear`, see the package's prefix cache), or off (`undefined`).
    /// `fingerprint_json` is a JSON array of strings naming what changes
    /// the values and the model cannot see itself (the repository and
    /// revision, the wasm build, deterministic kernels); the model adds
    /// its backend, weight format, KV storage and file hashes. A no-op on
    /// models that are not language models.
    #[wasm_bindgen(js_name = setPrefixCache)]
    pub fn set_prefix_cache(
        &self,
        store: Option<Object>,
        fingerprint_json: String,
    ) -> Result<(), JsValue> {
        let Kind::Language {
            model,
            prefix_cache,
            ..
        } = &self.kind
        else {
            return Ok(());
        };
        let Some(store) = store else {
            *prefix_cache.borrow_mut() = None;
            return Ok(());
        };
        let parts: Vec<String> = serde_json::from_str(&fingerprint_json).map_err(|e| {
            BindingError::invalid_argument(format!("invalid prefix cache fingerprint: {e}"))
        })?;
        let store = crate::prefix_store::JsPrefixStore::new(store)
            .map_err(BindingError::invalid_argument)?;
        let store: Rc<dyn webslm_models::PrefixStore> = Rc::new(store);
        let fingerprint = with_lm!(model, lm => lm.prefix_fingerprint(&parts));
        *prefix_cache.borrow_mut() = Some(PrefixCache::new(store, fingerprint));
        Ok(())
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
        match self.language("chat") {
            Ok((_, session)) => session.chat(messages_json, options_json, on_delta, on_prefill),
            Err(e) => reject(e),
        }
    }

    /// Answers a conversation with images or videos in the default
    /// session; see [`WasmSession::chat_with_media`].
    #[wasm_bindgen(js_name = chatWithMedia)]
    pub fn chat_with_media(
        &self,
        messages_json: String,
        options_json: String,
        media_json: String,
        media_data: Vec<u8>,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        match self.language("chat") {
            Ok((_, session)) => session.chat_with_media(
                messages_json,
                options_json,
                media_json,
                media_data,
                on_delta,
                on_prefill,
            ),
            Err(e) => reject(e),
        }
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
        match self.language("generate") {
            Ok((_, session)) => session.generate(prompt, options_json, on_delta, on_prefill),
            Err(e) => reject(e),
        }
    }

    /// Clears the default session (nothing to clear for an encoder).
    pub fn reset(&self) -> Result<(), JsValue> {
        match &self.kind {
            Kind::Language {
                default_session, ..
            } => default_session.reset(),
            Kind::Encoder(_) | Kind::Speech(_) => Ok(()),
        }
    }

    /// The tokenizer, whatever the kind of model.
    fn tokenizer(&self) -> &webslm_core::Tokenizer {
        match &self.kind {
            Kind::Language { model, .. } => with_lm!(model, lm => &lm.tokenizer),
            Kind::Encoder(encoder) => with_encoder!(encoder, enc => enc.tokenizer()),
            Kind::Speech(speech) => with_speech!(speech, m => m.tokenizer()),
        }
    }

    /// Encodes text into token ids (an encoder's tokenizer cuts texts at
    /// its limit, as `embed` does).
    pub fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, JsValue> {
        Ok(self
            .tokenizer()
            .encode(text, add_special_tokens)
            .map_err(BindingError::from)?)
    }

    /// Decodes token ids into text.
    pub fn detokenize(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, JsValue> {
        Ok(self
            .tokenizer()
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
        let (model, _) = self.language("renderChat")?;
        Ok(
            with_lm!(model, lm => lm.render_chat(&messages, &kwargs))
                .map_err(BindingError::from)?,
        )
    }
}

/// Serializes a description for JavaScript (maps as plain objects, `u64`
/// as numbers).
fn to_js<T: Serialize>(value: &T) -> Result<JsValue, BindingError> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| BindingError::new(crate::error::ENGINE, e.to_string()))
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
    /// The model's prefix cache, set on the session before each generation.
    prefix_cache: SharedPrefixCache,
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
    fn new(model: Engine, prefix_cache: SharedPrefixCache) -> Result<Self, BindingError> {
        let inner = match model {
            Engine::Cpu(model) => SessionInner::Cpu(Core::new(model, prefix_cache)?),
            Engine::Gpu(model) => SessionInner::Gpu(Core::new(model, prefix_cache)?),
        };
        Ok(Self {
            inner,
            length: Rc::new(Cell::new(0)),
        })
    }
}

impl<B: Backend + 'static> Core<B> {
    fn new(
        model: Rc<LanguageModel<B>>,
        prefix_cache: SharedPrefixCache,
    ) -> Result<Self, BindingError> {
        let session = Session::new(Rc::clone(&model))?;
        Ok(Self {
            model,
            prefix_cache,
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
        let prefix_cache = self.prefix_cache.borrow().clone();
        future_to_promise(async move {
            let mut lease = lease?;
            lease.get()?.set_prefix_cache(prefix_cache);
            let options = GenerateOptionsJs::parse(&options_json)?;
            let mut generate = options.to_generate_options(&model.generation_config)?;
            if generate.sampling.seed.is_none() && !generate.sampling.is_greedy() {
                generate.sampling.seed = Some(random_seed());
            }
            let session = lease.get()?;
            let generation = match input {
                GenerationInput::Chat(messages_json, media) => {
                    let messages = parse_messages(&messages_json)?;
                    let media = match media {
                        Some((json, data)) => parse_media(&json, &data)?,
                        None => Vec::new(),
                    };
                    let media_options = options.media.to_media_options()?;
                    session.chat_with_media(&messages, &media, &media_options, generate)
                }
                GenerationInput::Text(prompt) => session.complete(
                    &prompt,
                    options.add_special_tokens.unwrap_or(true),
                    generate,
                ),
            }
            .map_err(BindingError::from)?;

            let mut sink = JsSink {
                on_delta,
                on_prefill,
            };
            let mut summary = drive(generation, &mut sink).await?;
            summary.length = lease.get()?.len();
            Ok(to_js(&summary)?)
        })
    }

    fn fork(&self, length: &Rc<Cell<usize>>) -> Result<Self, BindingError> {
        let mut lease = self.lease(length)?;
        let session = lease.get()?.fork()?;
        Ok(Self {
            model: Rc::clone(&self.model),
            prefix_cache: Rc::clone(&self.prefix_cache),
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
            let session = lease.get()?;
            check_room(session, ids.len())?;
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
    /// Messages, and the description and bytes of their images and videos.
    Chat(String, Option<(String, Vec<u8>)>),
    Text(String),
}

/// Reports a generation to the JavaScript callbacks: `on_delta(text,
/// tokenId, info)` after every token and `on_prefill(done, total)` after
/// every piece of the prompt; either stops the generation by returning
/// `false` (or a promise resolving to `false`).
struct JsSink {
    on_delta: Function,
    on_prefill: Option<Function>,
}

impl GenerationSink for JsSink {
    type Error = JsValue;

    fn wants_prefill(&self) -> bool {
        self.on_prefill.is_some()
    }

    async fn prefill(&mut self, done: usize, total: usize) -> Result<bool, JsValue> {
        let Some(on_prefill) = &self.on_prefill else {
            return Ok(true);
        };
        let verdict = on_prefill.call2(
            &JsValue::NULL,
            &JsValue::from_f64(done as f64),
            &JsValue::from_f64(total as f64),
        )?;
        Ok(await_value(verdict).await? != JsValue::FALSE)
    }

    async fn token(&mut self, step: &Step) -> Result<bool, JsValue> {
        let verdict = self.on_delta.call3(
            &JsValue::NULL,
            &JsValue::from_str(&step.text),
            &JsValue::from_f64(f64::from(step.token)),
            &step_info(step)?,
        )?;
        Ok(await_value(verdict).await? != JsValue::FALSE)
    }
}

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
    /// `thinkingBudget`, `loopDetection`, `contextShift`, `speculative`
    /// (`"off"`, `"auto"` or a number of drafted tokens per pass).
    ///
    /// `on_delta(text, tokenId, info)` runs after every token; `info` is
    /// `undefined` or `{ logprob, topLogprobs: [id, logprob][], forced }`.
    /// Returning `false` (or a promise resolving to `false`) stops the
    /// generation before the next token. `on_prefill(done, total)`, when
    /// given, runs after every piece of the prompt (128 tokens) and may stop
    /// it the same way. Resolves to `{ text, tokens, finishReason,
    /// promptTokens, reusedTokens, generatedTokens, droppedTokens,
    /// speculativePasses, draftedTokens, acceptedTokens, length }`, plus
    /// `decodeDispatches` on WebGPU;
    /// `finishReason` is `"stop"`, `"stop_string"`, `"length"`,
    /// `"context_full"`, `"loop"` or `"aborted"`.
    pub fn chat(
        &self,
        messages_json: String,
        options_json: String,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        let input = GenerationInput::Chat(messages_json, None);
        with_core!(&self.inner, core => core.run_generation(&self.length, input, options_json, on_delta, on_prefill))
    }

    /// Answers a conversation whose messages hold image or video parts
    /// (`{"type": "image"}`, `{"type": "video"}`), with a vision-language
    /// model. `media_json` describes the images and videos, one per part in
    /// order, and `media_data` holds their RGBA pixels back to back (see
    /// `webslm_bindings::media`); the `media` generation option sets the
    /// video sampling (`maxFrames`, `fps`) and processor settings. Same
    /// callbacks and result as [`WasmSession::chat`].
    #[wasm_bindgen(js_name = chatWithMedia)]
    pub fn chat_with_media(
        &self,
        messages_json: String,
        options_json: String,
        media_json: String,
        media_data: Vec<u8>,
        on_delta: Function,
        on_prefill: Option<Function>,
    ) -> Promise {
        let input = GenerationInput::Chat(messages_json, Some((media_json, media_data)));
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
