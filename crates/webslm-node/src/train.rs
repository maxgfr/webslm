//! On-device training.
//!
//! Like models, a trainer lives on a thread of its own (GPU devices are
//! not `Send`): [`NativeTrainer`] holds the sending end of its command
//! channel and each call returns a promise the trainer's thread settles,
//! in the order the calls were made. Data groups and examples are
//! gathered on the JavaScript thread and handed over by `commit`.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use napi::Env;
use napi::bindgen_prelude::{Float32Array, Object, Uint32Array};
use napi_derive::napi;
use serde_json::Value;
use webslm_bindings::BindingError;
use webslm_bindings::error::{DISPOSED, UNSUPPORTED_DEVICE};
use webslm_bindings::options::Device as DeviceJs;
use webslm_bindings::train::{
    StepReportJs, TrainData, TrainEngine, TrainOptionsJs, TrainerInfo, example,
};
use webslm_models::train::{Group, TrainOptions};

use crate::reply::{Reply, Responder, js_error};

/// A call for the trainer's thread.
enum Command {
    Commit(Vec<Group>, Responder),
    Step(Responder),
    Files {
        format: String,
        base_model: Option<String>,
        reply: Responder,
    },
}

/// A model being trained, on its own thread.
#[napi]
pub struct NativeTrainer {
    commands: Option<mpsc::Sender<Command>>,
    data: TrainData,
    info: Value,
}

#[napi]
impl NativeTrainer {
    /// Loads the model in directory `dir` for training on a new thread.
    /// `options_json`: as for the WebAssembly engine (`TrainOptionsJs`);
    /// `device` is `auto` (any GPU), `gpu` (or `webgpu`) or `cpu`. Resolves
    /// to the trainer.
    #[napi(ts_return_type = "Promise<NativeTrainer>")]
    pub fn load<'env>(
        env: &'env Env,
        dir: String,
        options_json: String,
        threads: Option<u32>,
    ) -> napi::Result<Object<'env>> {
        let (reply, promise) = Responder::new(env)?;
        let parsed = TrainOptionsJs::parse(&options_json)
            .and_then(|parsed| Ok((parsed.to_options()?, parsed.device()?)));
        match parsed {
            Ok((options, device)) => spawn_trainer(
                PathBuf::from(dir),
                options,
                device,
                threads.map(|t| t as usize),
                reply,
            ),
            Err(error) => reply.reject(error),
        }
        Ok(promise)
    }

    /// Describes the trainer as loaded (see `TrainerInfo` in
    /// `webslm-bindings`; `device` is `"gpu"` or `"cpu"`).
    #[napi(ts_return_type = "Record<string, unknown>")]
    pub fn info(&self) -> Value {
        self.info.clone()
    }

    /// Adds a data group (`{ batchSize?, weight?, ce?, kl?, reduction?,
    /// sampling?, sampleWeights? }`); returns its index. Groups take
    /// effect at `commit`.
    #[napi]
    pub fn add_group(&mut self, env: Env, group_json: String) -> napi::Result<u32> {
        self.data
            .add_group(&group_json)
            .map(|i| i as u32)
            .map_err(|e| js_error(env, &e))
    }

    /// Adds a sequence to group `group` (teachers as for the WebAssembly
    /// engine: `"none"`, `"base"`, `"topk"`, `"logits"`).
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn add_example(
        &mut self,
        env: Env,
        group: u32,
        ids: Uint32Array,
        weights: Option<Float32Array>,
        teacher: String,
        k: u32,
        teacher_ids: Option<Uint32Array>,
        teacher_values: Option<Float32Array>,
    ) -> napi::Result<()> {
        let example = example(
            ids.to_vec(),
            weights.map(|w| w.to_vec()),
            &teacher,
            k as usize,
            teacher_ids.map(|t| t.to_vec()),
            teacher_values.map(|t| t.to_vec()),
        )
        .map_err(|e| js_error(env, &e))?;
        self.data
            .add_example(group as usize, example)
            .map_err(|e| js_error(env, &e))
    }

    /// Sets the groups added so far as the data steps draw from.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn commit<'env>(&mut self, env: &'env Env) -> napi::Result<Object<'env>> {
        let (reply, promise) = Responder::new(env)?;
        let groups = self.data.take_groups();
        self.send(Command::Commit(groups, reply));
        Ok(promise)
    }

    /// Runs one optimizer step; resolves to `{ step, lr, loss,
    /// groupLosses, tokens, clamped, timeMs }`.
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn step<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        let (reply, promise) = Responder::new(env)?;
        self.send(Command::Step(reply));
        Ok(promise)
    }

    /// The trained delta as files, `{ [name]: Uint8Array }` (`format`
    /// `"peft"`, the default, or `"dense"`).
    #[napi(ts_return_type = "Promise<Record<string, Uint8Array>>")]
    pub fn files<'env>(
        &self,
        env: &'env Env,
        format: Option<String>,
        base_model: Option<String>,
    ) -> napi::Result<Object<'env>> {
        let (reply, promise) = Responder::new(env)?;
        self.send(Command::Files {
            format: format.unwrap_or_else(|| "peft".to_owned()),
            base_model,
            reply,
        });
        Ok(promise)
    }

    /// Releases the trainer: its thread ends once the calls already made
    /// are done.
    #[napi]
    pub fn free(&mut self) {
        self.commands = None;
    }

    fn send(&self, command: Command) {
        let rejected = match &self.commands {
            Some(commands) => commands.send(command).err().map(|e| e.0),
            None => Some(command),
        };
        if let Some(command) = rejected {
            let reply = match command {
                Command::Commit(_, reply) | Command::Step(reply) => reply,
                Command::Files { reply, .. } => reply,
            };
            reply.reject(BindingError::new(DISPOSED, "this trainer was freed"));
        }
    }
}

fn spawn_trainer(
    dir: PathBuf,
    options: TrainOptions,
    device: DeviceJs,
    threads: Option<usize>,
    reply: Responder,
) {
    // On a spawn failure the closure, and the responder in it, is dropped,
    // which rejects the promise.
    let _ = std::thread::Builder::new()
        .name("webslm trainer".to_owned())
        .spawn(move || {
            crate::configure_threads(threads);
            let mut note = None;
            let gpu = match device {
                DeviceJs::Cpu => None,
                DeviceJs::WebGpu => match webslm_native::load::open_gpu() {
                    Ok(gpu) => Some(gpu),
                    Err(reason) => {
                        return reply.reject(BindingError::new(
                            UNSUPPORTED_DEVICE,
                            format!("device gpu: no GPU device ({reason})"),
                        ));
                    }
                },
                DeviceJs::Auto => match webslm_native::load::open_gpu() {
                    Ok(gpu) => Some(gpu),
                    Err(reason) => {
                        note = Some(format!("no GPU device ({reason}); training on the CPU"));
                        None
                    }
                },
            };
            let adapter = gpu.as_ref().map(|g| g.adapter_info().name.clone());
            let source = match webslm_native::source::open_source(&dir) {
                Ok(source) => source,
                Err(e) => return reply.reject(BindingError::from(e)),
            };
            let mut engine = match pollster::block_on(TrainEngine::load(&source, options, gpu)) {
                Ok(engine) => engine,
                Err(e) => return reply.reject(e),
            };
            let info = TrainerInfo {
                adapter,
                device_note: note,
                ..engine.info("gpu")
            };
            let (commands, receiver) = mpsc::channel::<Command>();
            reply.resolve(Reply::Trainer(NativeTrainer {
                commands: Some(commands),
                data: TrainData::default(),
                info: serde_json::to_value(&info).unwrap_or(Value::Null),
            }));
            for command in receiver {
                match command {
                    Command::Commit(groups, reply) => {
                        reply.settle(engine.set_groups(groups).map(|()| Reply::Unit));
                    }
                    Command::Step(reply) => {
                        let started = Instant::now();
                        let result = pollster::block_on(engine.step()).map(|report| {
                            let ms = started.elapsed().as_secs_f64() * 1e3;
                            Reply::Json(
                                serde_json::to_value(StepReportJs::new(&report, ms))
                                    .unwrap_or(Value::Null),
                            )
                        });
                        reply.settle(result);
                    }
                    Command::Files {
                        format,
                        base_model,
                        reply,
                    } => {
                        let result =
                            pollster::block_on(engine.files(&format, base_model.as_deref()));
                        reply.settle(result.map(Reply::Files));
                    }
                }
            }
        });
}
