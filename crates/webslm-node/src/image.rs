//! Text-to-image pipelines.
//!
//! Like language models, a pipeline lives on a thread of its own (GPU
//! devices are not `Send`): [`NativeImageModel`] holds the sending end of
//! its command channel, and each `generate` returns a promise that the
//! pipeline's thread settles. Generations run one after the other, in the
//! order they were asked for. Progress reaches the `onProgress` callback
//! through a threadsafe function, and a [`CancelToken`] stops a generation
//! before its next step.

use std::path::PathBuf;
use std::sync::mpsc;

use napi::bindgen_prelude::{FnArgs, Function, Object};
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi::{Env, Status};
use napi_derive::napi;
use serde_json::Value;
use webslm_bindings::BindingError;
use webslm_bindings::error::DISPOSED;
use webslm_bindings::image::{ImageLoadOptionsJs, ImageModelInfo, ImageOptionsJs, ImageProgressJs};
use webslm_bindings::options::Device as DeviceJs;
use webslm_models::{ImageOptions, ImageProgress};
use webslm_native::Device;
use webslm_native::image::{ImageLoadRequest, load_image};

use crate::model::{CancelToken, load_error};
use crate::reply::{Reply, Responder};

/// Settings of an image model load that only the native engine has.
#[napi(object)]
#[derive(Default)]
pub struct NativeImageLoadArgs {
    /// Directory of a standalone autoencoder (`config.json` and
    /// `diffusion_pytorch_model.safetensors`, e.g. `madebyollin/taesd`)
    /// replacing the pipeline's decoder.
    pub decoder_dir: Option<String>,
    /// CPU threads (see `NativeLoadArgs`).
    pub threads: Option<u32>,
}

/// The arguments of `onProgress(phase, step, steps)`.
type ProgressArgs = FnArgs<(String, u32, u32)>;
/// The `onProgress` callback, as JavaScript passes it.
type ProgressCallback<'a> = Function<'a, ProgressArgs, ()>;
type ProgressFn = ThreadsafeFunction<ImageProgressJs, (), ProgressArgs, Status, false>;

/// A generation for the pipeline's thread.
struct GenerateCommand {
    prompt: String,
    options: ImageOptions,
    on_progress: Option<ProgressFn>,
    cancel: Option<CancelToken>,
    reply: Responder,
}

/// A loaded text-to-image pipeline, running on its own thread.
#[napi]
pub struct NativeImageModel {
    commands: Option<mpsc::Sender<GenerateCommand>>,
    info: Value,
    /// The pipeline's default size, steps and guidance.
    defaults: ImageOptions,
}

#[napi]
impl NativeImageModel {
    /// Loads the pipeline in directory `dir` (`model_index.json` and its
    /// component folders) on a new thread. `options_json`: `{ format?,
    /// textFormat?, device?: "auto" | "gpu" | "webgpu" | "cpu" }`
    /// (defaults: f16 weights, the text encoder's as the others, `auto`,
    /// which takes any GPU). Resolves to the model.
    #[napi(ts_return_type = "Promise<NativeImageModel>")]
    pub fn load<'env>(
        env: &'env Env,
        dir: String,
        options_json: String,
        args: Option<NativeImageLoadArgs>,
    ) -> napi::Result<Object<'env>> {
        let (reply, promise) = Responder::new(env)?;
        match load_request(&dir, &options_json, args.unwrap_or_default()) {
            Ok((request, threads)) => spawn_image_model(request, threads, reply),
            Err(error) => reply.reject(error),
        }
        Ok(promise)
    }

    /// Describes the pipeline (see `ImageModelInfo` in `webslm-bindings`;
    /// `device` is `"gpu"` or `"cpu"`, `adapter` names the device).
    #[napi(ts_return_type = "Record<string, unknown>")]
    pub fn info(&self) -> Value {
        self.info.clone()
    }

    /// Generates an image of `prompt` (options as for the WebAssembly
    /// engine: `{ width?, height?, steps?, guidance?, seed?,
    /// negativePrompt? }`). Resolves to `{ width, height, seed, rgba }`
    /// (`rgba`: row-major 8-bit RGBA pixels); rejects with `ABORTED` when
    /// `cancel` stops it.
    #[napi(ts_return_type = "Promise<Record<string, unknown>>")]
    pub fn generate<'env>(
        &self,
        env: &'env Env,
        prompt: String,
        options_json: String,
        on_progress: Option<ProgressCallback<'_>>,
        cancel: Option<&CancelToken>,
    ) -> napi::Result<Object<'env>> {
        let (reply, promise) = Responder::new(env)?;
        let options = match ImageOptionsJs::parse(&options_json)
            .and_then(|o| o.to_image_options(&self.defaults))
        {
            Ok(options) => options,
            Err(error) => {
                reply.reject(error);
                return Ok(promise);
            }
        };
        let on_progress = match on_progress {
            Some(f) => Some(
                f.build_threadsafe_function::<ImageProgressJs>()
                    .callee_handled::<false>()
                    .build_callback(|ctx| {
                        Ok(FnArgs::from((
                            ctx.value.phase.to_owned(),
                            ctx.value.step as u32,
                            ctx.value.steps as u32,
                        )))
                    })?,
            ),
            None => None,
        };
        let command = GenerateCommand {
            prompt,
            options,
            on_progress,
            cancel: cancel.cloned(),
            reply,
        };
        match &self.commands {
            Some(commands) => {
                if let Err(mpsc::SendError(command)) = commands.send(command) {
                    command.reply.reject(unloaded());
                }
            }
            None => command.reply.reject(unloaded()),
        }
        Ok(promise)
    }

    /// Releases the pipeline: its thread ends once the generations already
    /// asked for are done.
    #[napi]
    pub fn free(&mut self) {
        self.commands = None;
    }
}

fn unloaded() -> BindingError {
    BindingError::new(DISPOSED, "this image model was unloaded")
}

/// The load request of `NativeImageModel.load`, and the CPU threads asked
/// for.
fn load_request(
    dir: &str,
    options_json: &str,
    args: NativeImageLoadArgs,
) -> Result<(ImageLoadRequest, Option<usize>), BindingError> {
    let parsed = ImageLoadOptionsJs::parse(options_json)?;
    let options = parsed.to_load_options()?;
    let device = match parsed.device()? {
        DeviceJs::Cpu => Device::Cpu,
        DeviceJs::WebGpu => Device::Gpu,
        DeviceJs::Auto => Device::Auto,
    };
    let request = ImageLoadRequest {
        dir: PathBuf::from(dir),
        decoder: args.decoder_dir.map(PathBuf::from),
        format: Some(options.weight_format),
        text_format: options.text_encoder_format,
        device,
    };
    Ok((request, args.threads.map(|t| t as usize)))
}

fn spawn_image_model(request: ImageLoadRequest, threads: Option<usize>, reply: Responder) {
    // On a spawn failure the closure, and the responder in it, is dropped,
    // which rejects the promise.
    let _ = std::thread::Builder::new()
        .name("webslm image model".to_owned())
        .spawn(move || {
            crate::configure_threads(threads);
            let loaded = match load_image(&request) {
                Ok(loaded) => loaded,
                Err(e) => return reply.reject(load_error(e)),
            };
            let gpu = loaded.engine.is_gpu();
            let mut info = ImageModelInfo::new(loaded.engine.info(), gpu, &loaded.options);
            info.device = if gpu { "gpu" } else { "cpu" };
            info.adapter = Some(loaded.device.clone());
            info.device_note = loaded.note.clone();
            let info = serde_json::to_value(&info).unwrap_or(Value::Null);
            let (commands, receiver) = mpsc::channel::<GenerateCommand>();
            reply.resolve(Reply::ImageModel(NativeImageModel {
                commands: Some(commands),
                info,
                defaults: loaded.engine.info().default_options(),
            }));
            for command in receiver {
                let GenerateCommand {
                    prompt,
                    options,
                    on_progress,
                    cancel,
                    reply,
                } = command;
                let steps = options.steps;
                let mut progress = |event: ImageProgress| {
                    if let Some(f) = &on_progress {
                        f.call(
                            ImageProgressJs::new(event, steps),
                            ThreadsafeFunctionCallMode::NonBlocking,
                        );
                    }
                    !cancel.as_ref().is_some_and(CancelToken::cancelled)
                };
                let result = loaded.engine.generate(&prompt, &options, &mut progress);
                reply.settle(result.map(Reply::Image).map_err(BindingError::from));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_requests_come_from_the_wasm_options() {
        let (request, threads) = load_request(
            "/models/sdxs",
            r#"{"format": "f32", "device": "webgpu"}"#,
            NativeImageLoadArgs {
                decoder_dir: Some("/models/taesd".to_owned()),
                threads: Some(2),
            },
        )
        .unwrap();
        assert_eq!(request.device, Device::Gpu);
        assert_eq!(request.format, Some(webslm_core::WeightFormat::F32));
        assert_eq!(request.decoder, Some(PathBuf::from("/models/taesd")));
        assert_eq!(threads, Some(2));
        let (request, _) = load_request("/m", "", NativeImageLoadArgs::default()).unwrap();
        assert_eq!(request.device, Device::Auto);
        assert_eq!(request.format, Some(webslm_core::WeightFormat::F16));
        assert!(load_request("/m", r#"{"steps": 2}"#, NativeImageLoadArgs::default()).is_err());
    }
}
