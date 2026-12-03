//! On-device training exposed to JavaScript.
//!
//! A [`WasmTrainer`] loads its own f32 copy of a llama-like model on WebGPU
//! or the CPU backend, takes its data group by group (`addGroup`) and
//! example by example (`addExample`, token ids and teacher values as typed
//! arrays), runs one optimizer step per `step()` call and exports the
//! trained delta as PEFT adapter files (`files()`). Training is
//! compute-bound: `device: "auto"` (the default) takes WebGPU whenever an
//! adapter is available. A trainer runs one call at a time and rejects
//! concurrent calls with `"BUSY"`.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::{Object, Promise, Reflect, Uint8Array};
use serde::Serialize;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;
use webslm_bindings::train::{
    StepReportJs, TrainData, TrainEngine, TrainOptionsJs, TrainerInfo, example,
};
use webslm_gpu::GpuBackend;

use crate::error::{BUSY, BindingError, ENGINE, UNSUPPORTED_DEVICE};
use crate::options::Device;
use crate::source::JsSource;

struct State {
    /// `None` while a call runs.
    engine: Option<TrainEngine>,
    data: TrainData,
    adapter: Option<String>,
    device_note: Option<String>,
}

impl State {
    fn take(&mut self) -> Result<TrainEngine, BindingError> {
        self.engine
            .take()
            .ok_or_else(|| BindingError::new(BUSY, "this trainer is already running a call"))
    }
}

/// A model being trained.
#[wasm_bindgen]
pub struct WasmTrainer {
    state: Rc<RefCell<State>>,
}

#[wasm_bindgen]
impl WasmTrainer {
    /// Loads the model of `source` for training. `options_json`: see
    /// `TrainOptionsJs` (`{ steps, method?, rank?, alpha?, targets?,
    /// layers?, lr?, ..., device? }`).
    pub async fn load(source: JsSource, options_json: String) -> Result<WasmTrainer, JsValue> {
        let parsed = TrainOptionsJs::parse(&options_json)?;
        let options = parsed.to_options()?;
        let mut adapter = None;
        let mut device_note = None;
        let gpu = match parsed.device()? {
            Device::Cpu => None,
            device => match GpuBackend::new().await {
                Ok(gpu) => {
                    let name = gpu.adapter_info().name.clone();
                    // Browsers often hide the adapter's name.
                    adapter = (!name.is_empty()).then_some(name);
                    Some(gpu)
                }
                Err(e) if device == Device::Auto => {
                    device_note = Some(format!("WebGPU unavailable ({e}); training on the CPU"));
                    None
                }
                Err(e) => {
                    return Err(BindingError::new(
                        UNSUPPORTED_DEVICE,
                        format!("WebGPU unavailable: {e}"),
                    )
                    .into());
                }
            },
        };
        let engine = TrainEngine::load(&source, options, gpu).await?;
        Ok(WasmTrainer {
            state: Rc::new(RefCell::new(State {
                engine: Some(engine),
                data: TrainData::default(),
                adapter,
                device_note,
            })),
        })
    }

    /// Describes the trainer (see `TrainerInfo`).
    pub fn info(&self) -> Result<JsValue, JsValue> {
        let state = self.state.borrow();
        let Some(engine) = &state.engine else {
            return Err(BindingError::new(BUSY, "this trainer is running a call").into());
        };
        let info = TrainerInfo {
            adapter: state.adapter.clone(),
            device_note: state.device_note.clone(),
            ..engine.info("webgpu")
        };
        Ok(to_js(&info)?)
    }

    /// Adds a data group (`TrainGroupJs`: `{ batchSize?, weight?, ce?,
    /// kl?, reduction?, sampling?, sampleWeights? }`); returns its index.
    /// Groups take effect at [`WasmTrainer::commit`].
    #[wasm_bindgen(js_name = addGroup)]
    pub fn add_group(&self, group_json: String) -> Result<usize, JsValue> {
        Ok(self.state.borrow_mut().data.add_group(&group_json)?)
    }

    /// Adds a sequence to group `group`: `teacher` is `"none"`, `"base"`,
    /// `"topk"` (`k` ids and probabilities per prediction) or `"logits"`.
    #[wasm_bindgen(js_name = addExample)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_example(
        &self,
        group: usize,
        ids: Vec<u32>,
        weights: Option<Vec<f32>>,
        teacher: String,
        k: usize,
        teacher_ids: Option<Vec<u32>>,
        teacher_values: Option<Vec<f32>>,
    ) -> Result<(), JsValue> {
        let example = example(ids, weights, &teacher, k, teacher_ids, teacher_values)?;
        Ok(self.state.borrow_mut().data.add_example(group, example)?)
    }

    /// Sets the groups added so far as the data steps draw from (replacing
    /// earlier ones).
    pub fn commit(&self) -> Result<(), JsValue> {
        let mut state = self.state.borrow_mut();
        let state = &mut *state;
        let Some(engine) = state.engine.as_mut() else {
            return Err(BindingError::new(BUSY, "this trainer is running a call").into());
        };
        Ok(state.data.commit(engine)?)
    }

    /// Runs one optimizer step; resolves to `{ step, lr, loss,
    /// groupLosses, tokens, clamped, timeMs }`.
    pub fn step(&self) -> Promise {
        let state = Rc::clone(&self.state);
        future_to_promise(async move {
            let mut engine = state.borrow_mut().take()?;
            let started = js_sys::Date::now();
            let result = engine.step().await;
            state.borrow_mut().engine = Some(engine);
            let report = result?;
            Ok(to_js(&StepReportJs::new(
                &report,
                js_sys::Date::now() - started,
            ))?)
        })
    }

    /// The trained delta as files, `{ [name]: Uint8Array }`: `format`
    /// `"peft"` (default: `adapter_config.json` and
    /// `adapter_model.safetensors`) or `"dense"` (`delta.safetensors`).
    /// `base_model` fills `base_model_name_or_path`.
    pub fn files(&self, format: Option<String>, base_model: Option<String>) -> Promise {
        let state = Rc::clone(&self.state);
        future_to_promise(async move {
            let engine = state.borrow_mut().take()?;
            let result = engine
                .files(format.as_deref().unwrap_or("peft"), base_model.as_deref())
                .await;
            state.borrow_mut().engine = Some(engine);
            let object = Object::new();
            for (name, bytes) in result? {
                Reflect::set(
                    &object,
                    &JsValue::from_str(&name),
                    &Uint8Array::from(bytes.as_slice()),
                )
                .map_err(|_| BindingError::new(ENGINE, "could not build the files"))?;
            }
            Ok(object.into())
        })
    }
}

fn to_js<T: Serialize>(value: &T) -> Result<JsValue, BindingError> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| BindingError::new(ENGINE, e.to_string()))
}
