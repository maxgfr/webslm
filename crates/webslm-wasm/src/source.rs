//! A [`WeightSource`] backed by JavaScript functions.

use std::ops::Range;
use std::rc::Rc;

use js_sys::{Array, ArrayBuffer, Function, Promise, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use webslm_core::checkpoint::is_gguf_file;
use webslm_core::gguf::GgufSource;
use webslm_core::hub::pick_gguf;
use webslm_core::{Error, Result, WeightSource};

/// Checkpoint files served by JavaScript.
///
/// `read(path, start?, end?)` returns (a promise of) a `Uint8Array` or an
/// `ArrayBuffer` holding the whole file, or bytes `start..end` (end
/// exclusive) when a range is given. A missing file is reported by
/// resolving to `null`/`undefined` or by rejecting with an error whose
/// `code` is `"NOT_FOUND"` (or whose `name` is `"NotFoundError"`, as OPFS
/// throws). The optional `list()` returns the file names of the checkpoint.
#[wasm_bindgen]
#[derive(Clone)]
pub struct JsSource {
    read: Function,
    list: Option<Function>,
}

#[wasm_bindgen]
impl JsSource {
    #[wasm_bindgen(constructor)]
    pub fn new(read: Function, list: Option<Function>) -> JsSource {
        JsSource { read, list }
    }
}

impl WeightSource for JsSource {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        let path = JsValue::from_str(file);
        let called = match &range {
            None => self.read.call1(&JsValue::NULL, &path),
            Some(r) => self.read.call3(
                &JsValue::NULL,
                &path,
                &JsValue::from_f64(r.start as f64),
                &JsValue::from_f64(r.end as f64),
            ),
        };
        let value = match called {
            Ok(value) => await_value(value)
                .await
                .map_err(|e| js_read_error(file, &e))?,
            Err(e) => return Err(js_read_error(file, &e)),
        };
        if value.is_null() || value.is_undefined() {
            return Err(Error::NotFound {
                file: file.to_owned(),
            });
        }
        let bytes = if let Some(array) = value.dyn_ref::<Uint8Array>() {
            array.to_vec()
        } else if value.is_instance_of::<ArrayBuffer>() {
            Uint8Array::new(&value).to_vec()
        } else {
            return Err(Error::Read {
                file: file.to_owned(),
                reason: "the source returned neither a Uint8Array nor an ArrayBuffer".to_owned(),
            });
        };
        if let Some(r) = range {
            let expected = r.end - r.start;
            if bytes.len() as u64 != expected {
                return Err(Error::Read {
                    file: file.to_owned(),
                    reason: format!(
                        "range {}..{}: expected {expected} bytes, got {}",
                        r.start,
                        r.end,
                        bytes.len()
                    ),
                });
            }
        }
        Ok(bytes)
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        let Some(list) = &self.list else {
            return Ok(None);
        };
        let value = match list.call0(&JsValue::NULL) {
            Ok(value) => await_value(value)
                .await
                .map_err(|e| js_read_error("(file list)", &e))?,
            Err(e) => return Err(js_read_error("(file list)", &e)),
        };
        if value.is_null() || value.is_undefined() {
            return Ok(None);
        }
        let array: Array = value.dyn_into().map_err(|_| Error::Read {
            file: "(file list)".to_owned(),
            reason: "list() must return an array of strings".to_owned(),
        })?;
        Ok(Some(array.iter().filter_map(|v| v.as_string()).collect()))
    }
}

/// The checkpoint a model loads: the files JavaScript serves, or one GGUF
/// file among them seen as a checkpoint (see [`GgufSource`]).
#[derive(Clone)]
pub enum ModelSource {
    Js(Rc<webslm_core::decision::DecisionSource<JsSource>>),
    Gguf(Rc<GgufSource<JsSource>>),
}

impl ModelSource {
    /// `source` as is, or its GGUF file `gguf`. Without a name, a source
    /// that lists GGUF files and no safetensors file runs its preferred
    /// GGUF file.
    pub async fn open(source: JsSource, gguf: Option<&str>) -> Result<Self> {
        let file = match gguf {
            Some(file) => Some(file.to_owned()),
            None => match source.list().await? {
                Some(names) if !names.iter().any(|n| n.ends_with(".safetensors")) => {
                    pick_gguf(&names).filter(|f| is_gguf_file(f))
                }
                _ => None,
            },
        };
        Ok(match file {
            Some(file) => Self::Gguf(Rc::new(GgufSource::open(source, file).await?)),
            None => Self::Js(Rc::new(
                webslm_core::decision::DecisionSource::open(source).await?,
            )),
        })
    }
}

impl WeightSource for ModelSource {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        match self {
            Self::Js(source) => source.read(file, range).await,
            Self::Gguf(source) => source.read(file, range).await,
        }
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        match self {
            Self::Js(source) => source.list().await,
            Self::Gguf(source) => source.list().await,
        }
    }
}

/// Awaits `value` when it is a promise (or any thenable).
pub(crate) async fn await_value(value: JsValue) -> std::result::Result<JsValue, JsValue> {
    if value.is_instance_of::<Promise>() || value.is_object() {
        JsFuture::from(Promise::resolve(&value)).await
    } else {
        Ok(value)
    }
}

/// Maps a JavaScript rejection to a core error, keeping "not found".
fn js_read_error(file: &str, error: &JsValue) -> Error {
    let property = |name: &str| {
        Reflect::get(error, &JsValue::from_str(name))
            .ok()
            .and_then(|v| v.as_string())
    };
    if property("code").as_deref() == Some("NOT_FOUND")
        || property("name").as_deref() == Some("NotFoundError")
    {
        return Error::NotFound {
            file: file.to_owned(),
        };
    }
    let reason = property("message")
        .or_else(|| error.as_string())
        .unwrap_or_else(|| "the source rejected the read".to_owned());
    Error::Read {
        file: file.to_owned(),
        reason,
    }
}
