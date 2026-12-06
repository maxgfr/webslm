//! Errors crossing the JavaScript boundary.
//!
//! Every error thrown by the bindings (WebAssembly and Node-API alike) is a
//! JavaScript `Error` whose `code` is one of the stable strings below, so
//! the TypeScript layer can rebuild a typed `WebslmError` without parsing
//! messages.

use webslm_models::ModelError;

/// A file the engine asked for does not exist in the source.
pub const NOT_FOUND: &str = "NOT_FOUND";
/// The checkpoint's architecture is not implemented.
pub const UNSUPPORTED_MODEL: &str = "UNSUPPORTED_MODEL";
/// A chat call on a checkpoint without a chat template.
pub const NO_CHAT_TEMPLATE: &str = "NO_CHAT_TEMPLATE";
/// The call does not fit the session state (rewinding a recurrent model,
/// empty prompt...).
pub const INVALID_STATE: &str = "INVALID_STATE";
/// Bad options or arguments.
pub const INVALID_ARGUMENT: &str = "INVALID_ARGUMENT";
/// A session is already running a call.
pub const BUSY: &str = "BUSY";
/// Reading a file failed (network, storage).
pub const READ_FAILED: &str = "READ_FAILED";
/// The model cannot do what was asked: generating text with an embedding
/// model, or embedding with a generative one.
pub const UNSUPPORTED_TASK: &str = "UNSUPPORTED_TASK";
/// Malformed checkpoint files.
pub const INVALID_CHECKPOINT: &str = "INVALID_CHECKPOINT";
/// A LoRA adapter that is malformed or does not fit the model.
pub const INVALID_ADAPTER: &str = "INVALID_ADAPTER";
/// The model does not fit in GPU memory: by the estimate made before
/// loading, or because the device failed an allocation.
pub const GPU_OUT_OF_MEMORY: &str = "GPU_OUT_OF_MEMORY";
/// The GPU device was lost (driver reset, GPU removed, tab in the
/// background too long): the model must be loaded again.
pub const GPU_DEVICE_LOST: &str = "GPU_DEVICE_LOST";
/// Any other error the GPU device reported (validation, internal).
pub const GPU_ERROR: &str = "GPU_ERROR";
/// The requested device or backend cannot run here.
pub const UNSUPPORTED_DEVICE: &str = "UNSUPPORTED_DEVICE";
/// The call was cancelled (an `AbortSignal` fired).
pub const ABORTED: &str = "ABORTED";
/// The model or session was unloaded or disposed.
pub const DISPOSED: &str = "DISPOSED";
/// Anything else raised by the engine.
pub const ENGINE: &str = "ENGINE";

/// Error raised by the bindings: a stable code and a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingError {
    pub code: &'static str,
    pub message: String,
}

impl BindingError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(INVALID_ARGUMENT, message)
    }

    pub fn busy() -> Self {
        Self::new(
            BUSY,
            "this session is already running a call; wait for it to finish",
        )
    }
}

impl From<ModelError> for BindingError {
    fn from(error: ModelError) -> Self {
        Self::new(model_error_code(&error), error.to_string())
    }
}

impl From<webslm_core::Error> for BindingError {
    fn from(error: webslm_core::Error) -> Self {
        Self::new(core_error_code(&error), error.to_string())
    }
}

impl std::fmt::Display for BindingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.message, self.code)
    }
}

impl std::error::Error for BindingError {}

#[cfg(feature = "wasm-bindgen")]
impl From<BindingError> for wasm_bindgen::JsValue {
    fn from(error: BindingError) -> Self {
        let js = js_sys::Error::new(&error.message);
        js.set_name("WebslmError");
        // Setting a property on a fresh object cannot fail.
        let _ = js_sys::Reflect::set(&js, &"code".into(), &error.code.into());
        js.into()
    }
}

/// Stable code of a model error.
pub fn model_error_code(error: &ModelError) -> &'static str {
    match error {
        ModelError::Core(core) => core_error_code(core),
        ModelError::UnsupportedArchitecture(_) => UNSUPPORTED_MODEL,
        ModelError::UnsupportedTask(_) => UNSUPPORTED_TASK,
        ModelError::Weights(_) => INVALID_CHECKPOINT,
        ModelError::State(_) => INVALID_STATE,
        ModelError::NoChatTemplate => NO_CHAT_TEMPLATE,
        ModelError::Cancelled => ABORTED,
        ModelError::InvalidTraining(_) | ModelError::InvalidDecision(_) => INVALID_ARGUMENT,
        ModelError::InsufficientMemory { backend, .. } if *backend == "webgpu" => GPU_OUT_OF_MEMORY,
        ModelError::Backend(source) => source
            .downcast_ref::<webslm_gpu::GpuError>()
            .map_or(ENGINE, gpu_error_code),
        _ => ENGINE,
    }
}

/// Stable code of a GPU backend error.
pub fn gpu_error_code(error: &webslm_gpu::GpuError) -> &'static str {
    use webslm_gpu::GpuError as E;
    match error {
        e if e.is_out_of_memory() => GPU_OUT_OF_MEMORY,
        e if e.is_device_lost() => GPU_DEVICE_LOST,
        E::Validation(_) | E::Internal(_) | E::Readback(_) | E::Upload(_) => GPU_ERROR,
        _ => ENGINE,
    }
}

/// Whether `device: "auto"` should retry on the CPU after this error: the
/// model did not fit in GPU memory, or the device failed.
pub fn is_gpu_failure(code: &str) -> bool {
    matches!(code, GPU_OUT_OF_MEMORY | GPU_DEVICE_LOST | GPU_ERROR)
}

/// Stable code of a core error.
pub fn core_error_code(error: &webslm_core::Error) -> &'static str {
    use webslm_core::Error as E;
    match error {
        E::NotFound { .. } => NOT_FOUND,
        E::Read { .. } => READ_FAILED,
        E::Unsupported(_) => UNSUPPORTED_MODEL,
        E::Adapter(_) => INVALID_ADAPTER,
        E::Media(_) | E::Audio(_) => INVALID_ARGUMENT,
        E::MissingHeaderLength { .. }
        | E::HeaderTooLarge { .. }
        | E::TruncatedHeader { .. }
        | E::InvalidHeader(_)
        | E::InvalidTensor { .. }
        | E::InvalidConfig(_)
        | E::ConfigField { .. }
        | E::NoWeights { .. }
        | E::InvalidFile { .. }
        | E::MissingTensor { .. } => INVALID_CHECKPOINT,
        _ => ENGINE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_codes() {
        let not_found = webslm_core::Error::NotFound {
            file: "x".to_owned(),
        };
        assert_eq!(core_error_code(&not_found), NOT_FOUND);
        assert_eq!(
            model_error_code(&ModelError::Core(not_found)),
            NOT_FOUND,
            "core errors keep their code through ModelError"
        );
        assert_eq!(
            model_error_code(&ModelError::UnsupportedArchitecture("gpt2".to_owned())),
            UNSUPPORTED_MODEL
        );
        assert_eq!(
            model_error_code(&ModelError::UnsupportedTask("x".to_owned())),
            UNSUPPORTED_TASK
        );
        assert_eq!(
            model_error_code(&ModelError::NoChatTemplate),
            NO_CHAT_TEMPLATE
        );
        assert_eq!(
            model_error_code(&ModelError::State("x".to_owned())),
            INVALID_STATE
        );
        assert_eq!(
            model_error_code(&ModelError::Core(webslm_core::Error::Adapter(
                "x".to_owned()
            ))),
            INVALID_ADAPTER
        );
        let oom = ModelError::InsufficientMemory {
            backend: "webgpu",
            needed: 2,
            available: 1,
            message: "too big".to_owned(),
        };
        assert_eq!(model_error_code(&oom), GPU_OUT_OF_MEMORY);
        let backend = |e: webslm_gpu::GpuError| model_error_code(&ModelError::Backend(Box::new(e)));
        assert_eq!(
            backend(webslm_gpu::GpuError::OutOfMemory("x".to_owned())),
            GPU_OUT_OF_MEMORY
        );
        assert_eq!(
            backend(webslm_gpu::GpuError::DeviceLost("x".to_owned())),
            GPU_DEVICE_LOST
        );
        assert_eq!(
            backend(webslm_gpu::GpuError::Validation("x".to_owned())),
            GPU_ERROR
        );
        assert_eq!(
            backend(webslm_gpu::GpuError::Unsupported("x".to_owned())),
            ENGINE
        );
        assert!(is_gpu_failure(GPU_DEVICE_LOST) && !is_gpu_failure(ENGINE));
        let err = BindingError::from(webslm_core::Error::NoWeights {
            looked_for: "x".to_owned(),
        });
        assert_eq!(err.code, INVALID_CHECKPOINT);
        assert!(err.message.contains("no safetensors"));
    }
}
