//! Errors crossing the JavaScript boundary.
//!
//! Every error thrown by the bindings is a JavaScript `Error` whose `name` is
//! `"WebslmError"` and whose `code` is one of the stable strings below, so
//! the TypeScript layer can rebuild a typed `WebslmError` without parsing
//! messages.

use wasm_bindgen::JsValue;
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
/// Malformed checkpoint files.
pub const INVALID_CHECKPOINT: &str = "INVALID_CHECKPOINT";
/// A LoRA adapter that is malformed or does not fit the model.
pub const INVALID_ADAPTER: &str = "INVALID_ADAPTER";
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

impl From<BindingError> for JsValue {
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
        ModelError::Weights(_) => INVALID_CHECKPOINT,
        ModelError::State(_) => INVALID_STATE,
        ModelError::NoChatTemplate => NO_CHAT_TEMPLATE,
        _ => ENGINE,
    }
}

/// Stable code of a core error.
pub fn core_error_code(error: &webslm_core::Error) -> &'static str {
    use webslm_core::Error as E;
    match error {
        E::NotFound { .. } => NOT_FOUND,
        E::Read { .. } => READ_FAILED,
        E::Unsupported(_) => UNSUPPORTED_MODEL,
        E::Adapter(_) => INVALID_ADAPTER,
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
        let err = BindingError::from(webslm_core::Error::NoWeights {
            looked_for: "x".to_owned(),
        });
        assert_eq!(err.code, INVALID_CHECKPOINT);
        assert!(err.message.contains("no safetensors"));
    }
}
