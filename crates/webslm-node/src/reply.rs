//! Answers sent from a model's thread to JavaScript: a [`Responder`]
//! settles the promise a call returned, from any thread, with a [`Reply`]
//! or a [`BindingError`] (a JavaScript `Error` carrying its stable `code`).

use napi::bindgen_prelude::{Float32Array, ToNapiValue, Uint32Array};
use napi::{Env, JsDeferred, JsError, JsValue, Unknown, sys};
use serde_json::Value;
use webslm_bindings::BindingError;

use crate::model::NativeSession;

/// What a call resolves to.
pub enum Reply {
    Unit,
    Number(f64),
    Text(String),
    Json(Value),
    Ids(Vec<u32>),
    /// One `Float32Array` per entry.
    Floats(Vec<Vec<f32>>),
    Forward(ForwardReply),
    Embeddings(EmbedReply),
    Session(NativeSession),
    Model(crate::model::NativeModel),
    /// `{ width, height, seed, rgba: Uint8Array }`.
    Image(webslm_models::GeneratedImage),
    ImageModel(crate::image::NativeImageModel),
    Trainer(crate::train::NativeTrainer),
    /// `{ [name]: Uint8Array }`.
    Files(Vec<(String, Vec<u8>)>),
}

/// The result of `score` and `step`: `{ logits?, hidden: { [i]: Float32Array },
/// positions, vocabSize, hiddenSize, length }`.
pub struct ForwardReply {
    pub logits: Option<Vec<f32>>,
    pub hidden: Vec<(usize, Vec<f32>)>,
    pub positions: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub length: usize,
}

/// The result of `embed`: `{ data: Float32Array, dimensions, tokens:
/// Uint32Array }`.
pub struct EmbedReply {
    pub data: Vec<f32>,
    pub dimensions: usize,
    pub tokens: Vec<u32>,
}

impl ToNapiValue for Reply {
    unsafe fn to_napi_value(env: sys::napi_env, value: Self) -> napi::Result<sys::napi_value> {
        // SAFETY: every arm hands `env`, the environment napi called us
        // with, to the conversion of a value it owns.
        unsafe {
            match value {
                Reply::Unit => <()>::to_napi_value(env, ()),
                Reply::Number(n) => f64::to_napi_value(env, n),
                Reply::Text(text) => String::to_napi_value(env, text),
                Reply::Json(json) => Value::to_napi_value(env, json),
                Reply::Ids(ids) => Uint32Array::to_napi_value(env, Uint32Array::new(ids)),
                Reply::Floats(rows) => Vec::<Float32Array>::to_napi_value(
                    env,
                    rows.into_iter().map(Float32Array::new).collect(),
                ),
                Reply::Forward(forward) => forward_to_napi(env, forward),
                Reply::Embeddings(embeddings) => embed_to_napi(env, embeddings),
                Reply::Session(session) => NativeSession::to_napi_value(env, session),
                Reply::Model(model) => crate::model::NativeModel::to_napi_value(env, model),
                Reply::Image(image) => image_to_napi(env, image),
                Reply::ImageModel(model) => {
                    crate::image::NativeImageModel::to_napi_value(env, model)
                }
                Reply::Trainer(trainer) => crate::train::NativeTrainer::to_napi_value(env, trainer),
                Reply::Files(files) => files_to_napi(env, files),
            }
        }
    }
}

/// # Safety
///
/// `env` must be the environment of the current napi call.
unsafe fn forward_to_napi(
    env: sys::napi_env,
    forward: ForwardReply,
) -> napi::Result<sys::napi_value> {
    let env = Env::from_raw(env);
    let mut result = napi::bindgen_prelude::Object::new(&env)?;
    if let Some(logits) = forward.logits {
        result.set("logits", Float32Array::new(logits))?;
    }
    let mut hidden = napi::bindgen_prelude::Object::new(&env)?;
    for (index, values) in forward.hidden {
        hidden.set(index.to_string(), Float32Array::new(values))?;
    }
    result.set("hidden", hidden)?;
    result.set("positions", forward.positions as f64)?;
    result.set("vocabSize", forward.vocab_size as f64)?;
    result.set("hiddenSize", forward.hidden_size as f64)?;
    result.set("length", forward.length as f64)?;
    // SAFETY: `result` was created in `env`, which is the current one.
    unsafe { napi::bindgen_prelude::Object::to_napi_value(env.raw(), result) }
}

/// # Safety
///
/// `env` must be the environment of the current napi call.
unsafe fn embed_to_napi(env: sys::napi_env, embed: EmbedReply) -> napi::Result<sys::napi_value> {
    let env = Env::from_raw(env);
    let mut result = napi::bindgen_prelude::Object::new(&env)?;
    result.set("data", Float32Array::new(embed.data))?;
    result.set("dimensions", embed.dimensions as f64)?;
    result.set("tokens", Uint32Array::new(embed.tokens))?;
    // SAFETY: `result` was created in `env`, which is the current one.
    unsafe { napi::bindgen_prelude::Object::to_napi_value(env.raw(), result) }
}

/// # Safety
///
/// `env` must be the environment of the current napi call.
unsafe fn image_to_napi(
    env: sys::napi_env,
    image: webslm_models::GeneratedImage,
) -> napi::Result<sys::napi_value> {
    let env = Env::from_raw(env);
    let mut result = napi::bindgen_prelude::Object::new(&env)?;
    result.set("width", image.width as f64)?;
    result.set("height", image.height as f64)?;
    // Seeds are below 2^53.
    result.set("seed", image.seed as f64)?;
    result.set("rgba", napi::bindgen_prelude::Uint8Array::new(image.rgba))?;
    // SAFETY: `result` was created in `env`, which is the current one.
    unsafe { napi::bindgen_prelude::Object::to_napi_value(env.raw(), result) }
}

/// # Safety
///
/// `env` must be the environment of the current napi call.
unsafe fn files_to_napi(
    env: sys::napi_env,
    files: Vec<(String, Vec<u8>)>,
) -> napi::Result<sys::napi_value> {
    let env = Env::from_raw(env);
    let mut result = napi::bindgen_prelude::Object::new(&env)?;
    for (name, bytes) in files {
        result.set(name, napi::bindgen_prelude::Uint8Array::new(bytes))?;
    }
    // SAFETY: `result` was created in `env`, which is the current one.
    unsafe { napi::bindgen_prelude::Object::to_napi_value(env.raw(), result) }
}

type Resolver = Box<dyn FnOnce(Env) -> napi::Result<Reply> + Send>;

/// Settles the promise of one call, from any thread. Dropping it unsettled
/// rejects the promise (the model's thread stopped).
pub struct Responder(JsDeferred<Reply, Resolver>);

impl Responder {
    /// A promise and the responder that settles it.
    pub fn new(env: &Env) -> napi::Result<(Self, napi::bindgen_prelude::Object<'_>)> {
        let (deferred, promise) = env.create_deferred::<Reply, Resolver>()?;
        Ok((Self(deferred), promise))
    }

    pub fn resolve(self, reply: Reply) {
        self.0.resolve(Box::new(move |_| Ok(reply)));
    }

    pub fn reject(self, error: BindingError) {
        self.0
            .resolve(Box::new(move |env| Err(js_error(env, &error))));
    }

    pub fn settle(self, result: Result<Reply, BindingError>) {
        match result {
            Ok(reply) => self.resolve(reply),
            Err(error) => self.reject(error),
        }
    }
}

/// A JavaScript `Error` with `code` set to the error's stable code and
/// `name` `"WebslmError"`, as an error napi rejects with as is.
pub fn js_error(env: Env, error: &BindingError) -> napi::Error {
    let js = JsError::from(napi::Error::new(error.code, error.message.clone())).into_unknown(env);
    if let Ok(mut object) = js.coerce_to_object() {
        let _ = object.set("name", "WebslmError");
    }
    let unknown: Unknown<'_> = js;
    napi::Error::from(unknown)
}
