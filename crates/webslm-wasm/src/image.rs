//! Text-to-image pipelines exposed to JavaScript.
//!
//! A [`WasmImageModel`] holds a `diffusers` pipeline (`model_index.json`
//! and its component folders) on the CPU backend or on WebGPU. Image
//! models are compute-bound: `device: "auto"` (the default) takes WebGPU
//! whenever an adapter is available, and falls back to the CPU when the
//! device cannot be created or cannot hold the model. A model runs one
//! generation at a time and rejects concurrent calls with `"BUSY"`.

use std::cell::Cell;
use std::rc::Rc;

use js_sys::{Function, Object, Promise, Reflect, Uint8Array};
use serde::Serialize;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;
use webslm_bindings::image::{ImageLoadOptionsJs, ImageModelInfo, ImageOptionsJs, ImageProgressJs};
use webslm_cpu::CpuBackend;
use webslm_gpu::GpuBackend;
use webslm_models::{DiffusionInfo, DiffusionModel, GeneratedImage, ImageProgress};

use crate::error::{BUSY, BindingError, ENGINE, is_gpu_failure};
use crate::options::Device;
use crate::source::JsSource;

/// A loaded pipeline on one of the backends.
#[derive(Clone)]
enum ImageEngine {
    Cpu(Rc<DiffusionModel<CpuBackend>>),
    Gpu(Rc<DiffusionModel<GpuBackend>>),
}

impl ImageEngine {
    fn info(&self) -> &DiffusionInfo {
        match self {
            Self::Cpu(m) => m.info(),
            Self::Gpu(m) => m.info(),
        }
    }
}

/// A loaded text-to-image pipeline.
#[wasm_bindgen]
pub struct WasmImageModel {
    engine: ImageEngine,
    info: ImageModelInfo,
    busy: Rc<Cell<bool>>,
}

#[wasm_bindgen]
impl WasmImageModel {
    /// Loads a pipeline from `source`. `options_json`:
    /// `{ format?: "f16" | "f32" | "bf16" | "q8" | ..., textFormat?,
    /// device?: "cpu" | "webgpu" | "auto" }` (defaults: f16 weights, the
    /// text encoder's as the others, `auto`). `decoder`,
    /// when given, serves a standalone autoencoder (`config.json` and
    /// `diffusion_pytorch_model.safetensors`, e.g. `madebyollin/taesd`)
    /// that replaces the pipeline's decoder.
    pub async fn load(
        source: JsSource,
        options_json: String,
        decoder: Option<JsSource>,
    ) -> Result<WasmImageModel, JsValue> {
        let parsed = ImageLoadOptionsJs::parse(&options_json)?;
        let options = parsed.to_load_options()?;
        let device = parsed.device()?;
        let load_cpu = || async {
            DiffusionModel::load(&source, decoder.as_ref(), CpuBackend, &options)
                .await
                .map(|m| ImageEngine::Cpu(Rc::new(m)))
                .map_err(BindingError::from)
        };
        let mut device_note = None;
        let mut adapter = None;
        let engine = match device {
            Device::Cpu => load_cpu().await?,
            Device::WebGpu | Device::Auto => match GpuBackend::new().await {
                Ok(gpu) => {
                    let name = gpu.adapter_info().name.clone();
                    match DiffusionModel::load(&source, decoder.as_ref(), gpu, &options).await {
                        Ok(model) => {
                            // Browsers often hide the adapter's name.
                            adapter = (!name.is_empty()).then_some(name);
                            ImageEngine::Gpu(Rc::new(model))
                        }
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
                Err(e) if device == Device::Auto => {
                    device_note = Some(format!("WebGPU unavailable ({e}); running on the CPU"));
                    load_cpu().await?
                }
                Err(e) => {
                    return Err(BindingError::new(
                        crate::error::UNSUPPORTED_DEVICE,
                        format!("WebGPU unavailable: {e}"),
                    )
                    .into());
                }
            },
        };
        let mut info = ImageModelInfo::new(
            engine.info(),
            matches!(engine, ImageEngine::Gpu(_)),
            &options,
        );
        info.adapter = adapter;
        info.device_note = device_note;
        Ok(WasmImageModel {
            engine,
            info,
            busy: Rc::new(Cell::new(false)),
        })
    }

    /// Describes the pipeline (see [`ImageModelInfo`]).
    pub fn info(&self) -> Result<JsValue, JsValue> {
        Ok(to_js(&self.info)?)
    }

    /// Generates an image of `prompt`. `options_json`: `{ width?, height?,
    /// steps?, guidance?, seed?, negativePrompt? }` (see `ImageOptionsJs`).
    /// `on_progress(phase, step, steps)` is called before encoding the
    /// prompt, before each denoising step and before decoding; returning
    /// `false` stops the generation (it rejects with `"ABORTED"`).
    /// Resolves to `{ width, height, seed, rgba: Uint8Array }` (row-major
    /// 8-bit RGBA).
    pub fn generate(
        &self,
        prompt: String,
        options_json: String,
        on_progress: Option<Function>,
    ) -> Promise {
        let engine = self.engine.clone();
        let busy = Rc::clone(&self.busy);
        let defaults = self.engine.info().default_options();
        future_to_promise(async move {
            let options = ImageOptionsJs::parse(&options_json)?.to_image_options(&defaults)?;
            if busy.replace(true) {
                return Err(
                    BindingError::new(BUSY, "this image model is already generating").into(),
                );
            }
            let steps = options.steps;
            let mut progress = |event: ImageProgress| match &on_progress {
                None => true,
                Some(f) => {
                    let event = ImageProgressJs::new(event, steps);
                    match f.call3(
                        &JsValue::NULL,
                        &JsValue::from_str(event.phase),
                        &JsValue::from_f64(event.step as f64),
                        &JsValue::from_f64(event.steps as f64),
                    ) {
                        Ok(value) => value.as_bool() != Some(false),
                        // A throwing callback stops the generation.
                        Err(_) => false,
                    }
                }
            };
            let result = match &engine {
                ImageEngine::Cpu(m) => m.generate(&prompt, &options, &mut progress).await,
                ImageEngine::Gpu(m) => m.generate(&prompt, &options, &mut progress).await,
            };
            busy.set(false);
            let image = result.map_err(BindingError::from)?;
            Ok(image_to_js(&image)?.into())
        })
    }
}

/// `{ width, height, seed, rgba }`.
fn image_to_js(image: &GeneratedImage) -> Result<Object, BindingError> {
    let object = Object::new();
    let set = |key: &str, value: JsValue| {
        Reflect::set(&object, &JsValue::from_str(key), &value)
            .map(|_| ())
            .map_err(|_| BindingError::new(ENGINE, "could not build the image result"))
    };
    set("width", JsValue::from_f64(image.width as f64))?;
    set("height", JsValue::from_f64(image.height as f64))?;
    // Seeds are below 2^53.
    set("seed", JsValue::from_f64(image.seed as f64))?;
    set("rgba", Uint8Array::from(image.rgba.as_slice()).into())?;
    Ok(object)
}

fn to_js<T: Serialize>(value: &T) -> Result<JsValue, BindingError> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| BindingError::new(ENGINE, e.to_string()))
}
