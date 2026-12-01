//! Converted (quantized) weights kept in the JavaScript model cache (OPFS
//! in browsers, the cache directory in Node), so that loading a model again
//! skips converting its checkpoint: the file of
//! [`webslm_core::weight_file`], the one the command-line tool keeps next to
//! its snapshots.
//!
//! JavaScript owns the storage and hands over two functions: `read(start,
//! end)` for the bytes of the file already stored (`size` bytes, `0` when
//! there is none) and `write(chunk)` to append to the file being written.
//! A valid file for the key serves every weight it holds; otherwise the
//! converted weights are written as the model loads, and
//! [`JsWeightCache::finish`] reports whether the new file is complete.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::{Function, Uint8Array};
use serde::Serialize;
use wasm_bindgen::prelude::*;
use webslm_core::weight_file::{self, Entries, FOOTER_LEN, HEADER_LEN, WeightFileWriter};
use webslm_core::{HostWeight, LocalFuture, WeightCache, WeightFormat};

use crate::source::await_value;

/// The converted-weight file of one model load (see the module docs).
#[wasm_bindgen]
#[derive(Clone)]
pub struct JsWeightCache {
    inner: Rc<Inner>,
}

struct Inner {
    /// What the weights are converted from, e.g. `"org/name@sha"`.
    key: String,
    size: u64,
    read: Function,
    write: Function,
    state: RefCell<State>,
}

enum State {
    /// Not opened for a load yet.
    Closed,
    /// A valid file: weights are read from it.
    Reading {
        entries: Entries,
        hits: usize,
        misses: usize,
        bytes: u64,
    },
    /// No valid file: converted weights are written as they come.
    Writing {
        writer: WeightFileWriter,
        failed: bool,
    },
}

/// What a load did with the cache, in `info().weightCache`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WeightCacheOutcome {
    /// `"hit"`: the weights came from the stored file (`misses` of them
    /// were converted again: the file is stale and should be removed);
    /// `"written"`: they were converted and the new file is complete;
    /// `"failed"`: writing failed (the partial file should be removed);
    /// `"unused"`: nothing was read or written (formats that are not
    /// block-quantized are not cached).
    pub status: &'static str,
    /// Weights read or written.
    pub weights: usize,
    /// Bytes read from the file, or its size once written.
    pub bytes: u64,
    pub misses: usize,
}

impl Default for WeightCacheOutcome {
    fn default() -> Self {
        Self {
            status: "unused",
            weights: 0,
            bytes: 0,
            misses: 0,
        }
    }
}

#[wasm_bindgen]
impl JsWeightCache {
    /// `key` names the converted checkpoint (`"org/name@sha"`; the load
    /// format is appended). `read(start, end)` resolves to bytes
    /// `[start, end)` of the stored file of `size` bytes (`0`: none);
    /// `write(chunk)` appends to the new file and may return a promise.
    #[wasm_bindgen(constructor)]
    pub fn new(key: String, size: f64, read: Function, write: Function) -> JsWeightCache {
        JsWeightCache {
            inner: Rc::new(Inner {
                key,
                size: if size.is_finite() && size > 0.0 {
                    size as u64
                } else {
                    0
                },
                read,
                write,
                state: RefCell::new(State::Closed),
            }),
        }
    }
}

impl JsWeightCache {
    /// Opens the cache for a load in `format`: reads the stored file's
    /// index when it is valid, else starts the new file. `None` for
    /// formats not worth caching (float formats convert quickly).
    pub(crate) async fn open(&self, format: WeightFormat) -> Option<Rc<dyn WeightCache>> {
        if !format.is_block_quantized() {
            return None;
        }
        let inner = &self.inner;
        let key = inner.full_key(format);
        let state = match inner.read_index(&key).await {
            Some(entries) => State::Reading {
                entries,
                hits: 0,
                misses: 0,
                bytes: 0,
            },
            None => {
                let failed = inner.append(&weight_file::header()).await.is_err();
                State::Writing {
                    writer: WeightFileWriter::new(),
                    failed,
                }
            }
        };
        *inner.state.borrow_mut() = state;
        Some(Rc::new(Handle {
            inner: Rc::clone(inner),
            format,
        }))
    }

    /// Ends the load: completes a new file with its index. Call it once the
    /// model is loaded.
    pub(crate) async fn finish(&self, format: WeightFormat) -> WeightCacheOutcome {
        let state = std::mem::replace(&mut *self.inner.state.borrow_mut(), State::Closed);
        match state {
            State::Closed => WeightCacheOutcome::default(),
            State::Reading {
                hits,
                misses,
                bytes,
                ..
            } => WeightCacheOutcome {
                status: "hit",
                weights: hits,
                bytes,
                misses,
            },
            State::Writing { writer, failed } => {
                if writer.is_empty() && !failed {
                    return WeightCacheOutcome::default();
                }
                let tail = writer.finish(&self.inner.full_key(format));
                let failed = failed || self.inner.append(&tail).await.is_err();
                WeightCacheOutcome {
                    status: if failed { "failed" } else { "written" },
                    weights: writer.len(),
                    bytes: writer.offset() + tail.len() as u64,
                    misses: 0,
                }
            }
        }
    }
}

impl Inner {
    fn full_key(&self, format: WeightFormat) -> String {
        format!("{} {}", self.key, format.as_str())
    }

    async fn read_range(&self, start: u64, end: u64) -> Option<Vec<u8>> {
        let value = self
            .read
            .call2(
                &JsValue::NULL,
                &JsValue::from_f64(start as f64),
                &JsValue::from_f64(end as f64),
            )
            .ok()?;
        let value = await_value(value).await.ok()?;
        let bytes = value.dyn_into::<Uint8Array>().ok()?.to_vec();
        (bytes.len() as u64 == end - start).then_some(bytes)
    }

    /// The index of the stored file, when it is valid for `key`.
    async fn read_index(&self, key: &str) -> Option<Entries> {
        let size = self.size;
        if size < HEADER_LEN + FOOTER_LEN {
            return None;
        }
        let header = self.read_range(0, HEADER_LEN).await?;
        if !weight_file::check_header(&header) {
            return None;
        }
        let footer = self.read_range(size - FOOTER_LEN, size).await?;
        let index = weight_file::parse_footer(&footer, size)?;
        let bytes = self.read_range(index.start, index.end).await?;
        weight_file::parse_index(&bytes, key, index.start)
    }

    async fn append(&self, bytes: &[u8]) -> Result<(), JsValue> {
        let chunk = Uint8Array::from(bytes);
        let value = self.write.call1(&JsValue::NULL, &chunk)?;
        await_value(value).await.map(|_| ())
    }
}

/// The [`WeightCache`] a load uses.
struct Handle {
    inner: Rc<Inner>,
    format: WeightFormat,
}

impl WeightCache for Handle {
    // Storage is asynchronous: only the async methods are used.
    fn get(&self, _name: &str, _format: WeightFormat) -> Option<HostWeight> {
        None
    }

    fn put(&self, _name: &str, _format: WeightFormat, _weight: &HostWeight) {}

    fn get_async<'a>(
        &'a self,
        name: &'a str,
        format: WeightFormat,
    ) -> LocalFuture<'a, Option<HostWeight>> {
        Box::pin(async move {
            let entry = match &*self.inner.state.borrow() {
                State::Reading { entries, .. } => entries.get(name, format).cloned(),
                _ => return None,
            };
            let weight = match entry {
                Some(entry) => {
                    let range = entry.range();
                    self.inner
                        .read_range(range.start, range.end)
                        .await
                        .and_then(|data| entry.decode(&data))
                        .map(|w| (w, range.end - range.start))
                }
                None => None,
            };
            if let State::Reading {
                hits,
                misses,
                bytes,
                ..
            } = &mut *self.inner.state.borrow_mut()
            {
                match &weight {
                    Some((_, len)) => {
                        *hits += 1;
                        *bytes += len;
                    }
                    None => *misses += 1,
                }
            }
            weight.map(|(w, _)| w)
        })
    }

    fn put_async<'a>(
        &'a self,
        name: &'a str,
        format: WeightFormat,
        weight: &'a HostWeight,
    ) -> LocalFuture<'a, ()> {
        Box::pin(async move {
            let bytes = match &mut *self.inner.state.borrow_mut() {
                State::Writing {
                    writer,
                    failed: false,
                } => writer.add(name, format, weight),
                _ => return,
            };
            if self.inner.append(&bytes).await.is_err()
                && let State::Writing { failed, .. } = &mut *self.inner.state.borrow_mut()
            {
                *failed = true;
            }
        })
    }
}

impl std::fmt::Debug for Handle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handle")
            .field("key", &self.inner.key)
            .field("format", &self.format)
            .finish()
    }
}
