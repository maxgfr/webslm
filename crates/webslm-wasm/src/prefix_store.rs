//! The prefix KV cache's storage in JavaScript (see
//! `webslm_models::prefix_cache`): the package keeps the entries in the
//! Origin Private File System in browsers (else the Cache API, else
//! memory) and in the cache directory in Node, and hands over an object
//! whose methods take a key (64 hex characters) and may return promises:
//! `contains(key)` → boolean, `get(key)` → `Uint8Array | undefined`,
//! `put(key, bytes)`, `remove(key)`, `clear()`. A method that throws or
//! rejects counts as a miss (or a failed write): the cache is best-effort.

use js_sys::{Function, Object, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;
use webslm_models::prefix_cache::{PrefixStore, StoreFuture};

use crate::source::await_value;

/// A [`PrefixStore`] calling a JavaScript object (see the module docs).
pub(crate) struct JsPrefixStore {
    target: Object,
}

impl JsPrefixStore {
    /// Wraps `target`; fails when a method is missing.
    pub(crate) fn new(target: Object) -> Result<Self, String> {
        for name in ["contains", "get", "put", "remove", "clear"] {
            let method = Reflect::get(&target, &JsValue::from_str(name)).unwrap_or_default();
            if !method.is_function() {
                return Err(format!("the prefix cache store has no `{name}` method"));
            }
        }
        Ok(Self { target })
    }

    /// Calls `name(args...)` and awaits its result.
    async fn call(&self, name: &str, args: &[JsValue]) -> Result<JsValue, JsValue> {
        let method: Function = Reflect::get(&self.target, &JsValue::from_str(name))?.dyn_into()?;
        let result = match args {
            [] => method.call0(&self.target),
            [a] => method.call1(&self.target, a),
            [a, b] => method.call2(&self.target, a, b),
            _ => return Err(JsValue::from_str("too many arguments")),
        }?;
        await_value(result).await
    }
}

impl PrefixStore for JsPrefixStore {
    fn contains<'a>(&'a self, key: &'a str) -> StoreFuture<'a, bool> {
        Box::pin(async move {
            self.call("contains", &[JsValue::from_str(key)])
                .await
                .is_ok_and(|v| v.is_truthy())
        })
    }

    fn get<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<Vec<u8>>> {
        Box::pin(async move {
            let value = self.call("get", &[JsValue::from_str(key)]).await.ok()?;
            value
                .dyn_into::<Uint8Array>()
                .ok()
                .map(|bytes| bytes.to_vec())
        })
    }

    fn put<'a>(&'a self, key: &'a str, entry: Vec<u8>) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let bytes = Uint8Array::from(entry.as_slice());
            let _ = self
                .call("put", &[JsValue::from_str(key), bytes.into()])
                .await;
        })
    }

    fn remove<'a>(&'a self, key: &'a str) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let _ = self.call("remove", &[JsValue::from_str(key)]).await;
        })
    }

    fn clear(&self) -> StoreFuture<'_, ()> {
        Box::pin(async move {
            let _ = self.call("clear", &[]).await;
        })
    }
}
