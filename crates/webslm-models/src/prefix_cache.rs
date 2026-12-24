//! Persistent, content-addressed prefix KV cache.
//!
//! A [`Session`](crate::Session) already reuses the cached prefix of its own
//! state. A [`PrefixCache`] keeps whole model states, keyed by the exact
//! token prefix they hold, outside any session, so that a later request
//! (in another session, another process, after a restart) that starts with
//! the same tokens loads the state instead of computing it again, as
//! DeepSeek's context caching does on disk.
//!
//! - **Units.** States are stored at multiples of a block of tokens
//!   ([`PrefixCache::block`], 64 by default) where a prompt has a natural
//!   boundary: the end of the system prompt, the end of the history before
//!   the new turn, and the end of the prompt (each rounded down to a
//!   block). A hit is the longest stored unit that is a prefix of the new
//!   prompt; matching is exact (the stored tokens are compared, not only
//!   their hash).
//! - **Keys.** The SHA-256 of a fingerprint of everything that changes the
//!   values ([`LanguageModel::prefix_fingerprint`](crate::LanguageModel::prefix_fingerprint):
//!   the model repository and revision, the weight format, the KV storage,
//!   the backend, the configuration and tokenizer files, the capacity),
//!   followed by the prefix's token ids.
//! - **Entries.** Every layer's state ([`StateSnapshot`]): the KV caches
//!   (the window only for sliding-window layers, codes and scales for int8
//!   and int4 caches), convolution histories and Gated DeltaNet states, all as
//!   stored, so that a state loaded from the cache continues bit for bit
//!   like the one that was saved ([`encode`], [`decode`]). An entry starts
//!   with a magic number, a format version and the fingerprint and ends with
//!   a CRC-32 of its bytes: a corrupt entry, an entry of another format
//!   version or of another model is rejected ([`EntryError`]), dropped from
//!   the store and the prefix recomputed.
//! - **Stores.** [`PrefixStore`] is the storage: [`MemoryStore`] (an LRU
//!   in memory, shared by every session of a process: `webslm serve`
//!   uses one), [`TieredStore`] (memory in front of a slower store);
//!   `webslm-native` adds a directory on disk and the browser package the
//!   Origin Private File System.
//!
//! States holding image or video tokens, states of models with KV eviction
//! or with an adapter applied are not cached.

use std::cell::Cell;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};

use sha2::{Digest, Sha256};
use webslm_ops::{Backend, KvCacheOptions, KvDtype, KvInt4Snapshot, KvInt8Snapshot, KvSnapshot};

use crate::text::{LayerSnapshot, State, StateSnapshot, TextModel};

/// Version of the entry layout; entries of another version are rejected.
pub const FORMAT_VERSION: u32 = 1;

/// First bytes of every entry.
const MAGIC: &[u8; 8] = b"WSLMPKV\0";

/// Default block: units are stored at multiples of this many tokens.
pub const DEFAULT_BLOCK: usize = 64;

/// Default shortest unit stored, in tokens: shorter prefixes are quick to
/// recompute.
pub const DEFAULT_MIN_TOKENS: usize = 128;

/// A future returned by a [`PrefixStore`].
pub type StoreFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Where a [`PrefixCache`] keeps its entries. Keys are lowercase hex
/// strings of 64 characters. Stores are best-effort: a failed write or
/// read is a miss, never an error of the generation.
pub trait PrefixStore {
    /// Whether an entry is stored under `key` (without reading it).
    fn contains<'a>(&'a self, key: &'a str) -> StoreFuture<'a, bool>;
    /// The entry stored under `key`.
    fn get<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<Vec<u8>>>;
    /// Stores `entry` under `key`, evicting older entries past the size
    /// limit.
    fn put<'a>(&'a self, key: &'a str, entry: Vec<u8>) -> StoreFuture<'a, ()>;
    /// Drops the entry stored under `key`.
    fn remove<'a>(&'a self, key: &'a str) -> StoreFuture<'a, ()>;
    /// Drops every entry.
    fn clear(&self) -> StoreFuture<'_, ()>;
    /// Entries and bytes held, when the store knows.
    fn usage(&self) -> Option<StoreUsage> {
        None
    }
    /// The largest entry the store keeps, when it has a limit: larger ones
    /// are not computed.
    fn max_entry_bytes(&self) -> Option<u64> {
        None
    }
}

/// What a [`PrefixStore`] holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreUsage {
    /// Entries stored.
    pub entries: usize,
    /// Bytes of those entries.
    pub bytes: u64,
    /// The size limit.
    pub max_bytes: u64,
}

// ---------------------------------------------------------------------------
// Keys and fingerprints
// ---------------------------------------------------------------------------

/// The fingerprint of `parts` (strings naming everything that changes a
/// state's values; see
/// [`LanguageModel::prefix_fingerprint`](crate::LanguageModel::prefix_fingerprint)).
pub fn fingerprint<S: AsRef<str>>(parts: &[S]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(MAGIC);
    hasher.update(FORMAT_VERSION.to_le_bytes());
    for part in parts {
        let part = part.as_ref().as_bytes();
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().into()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Keys of the prefixes of `tokens` of the given lengths (ascending, each at
/// most `tokens.len()`), hashed in one pass.
fn prefix_keys(fingerprint: &[u8; 32], tokens: &[u32], lens: &[usize]) -> Vec<String> {
    let mut hasher = Sha256::new();
    hasher.update(fingerprint);
    let mut at = 0;
    let mut keys = Vec::with_capacity(lens.len());
    for &len in lens {
        for token in &tokens[at..len] {
            hasher.update(token.to_le_bytes());
        }
        at = len;
        keys.push(hex(&hasher.clone().finalize()));
    }
    keys
}

/// The key of a prefix.
pub fn prefix_key(fingerprint: &[u8; 32], tokens: &[u32]) -> String {
    prefix_keys(fingerprint, tokens, &[tokens.len()]).remove(0)
}

// ---------------------------------------------------------------------------
// Entries
// ---------------------------------------------------------------------------

/// Why an entry was rejected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EntryError {
    /// Not an entry (another file, or truncated before its header).
    #[error("not a prefix cache entry")]
    NotAnEntry,
    /// Written by another version of the format.
    #[error("prefix cache entry of format version {0}, expected {FORMAT_VERSION}")]
    Version(u32),
    /// The checksum does not match: the entry is corrupt or truncated.
    #[error("corrupt prefix cache entry (checksum mismatch)")]
    Checksum,
    /// Computed with another model or configuration.
    #[error("prefix cache entry of another model or configuration")]
    Fingerprint,
    /// The contents are inconsistent.
    #[error("malformed prefix cache entry: {0}")]
    Malformed(String),
}

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: usize) {
        self.0.extend_from_slice(&(v as u64).to_le_bytes());
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u64(v.len());
        self.0.reserve(v.len() * 4);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u64(v.len());
        self.0.extend_from_slice(v);
    }
    fn u16s(&mut self, v: &[u16]) {
        self.u64(v.len());
        self.0.reserve(v.len() * 2);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

fn short() -> EntryError {
    EntryError::Malformed("truncated".to_owned())
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], EntryError> {
        let end = self.at.checked_add(n).ok_or_else(short)?;
        let slice = self.data.get(self.at..end).ok_or_else(short)?;
        self.at = end;
        Ok(slice)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], EntryError> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8, EntryError> {
        Ok(self.array::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32, EntryError> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<usize, EntryError> {
        usize::try_from(u64::from_le_bytes(self.array()?))
            .map_err(|_| EntryError::Malformed("length overflow".to_owned()))
    }
    fn f32s(&mut self) -> Result<Vec<f32>, EntryError> {
        let n = self.u64()?;
        let bytes = self.take(n.checked_mul(4).ok_or_else(short)?)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }
    fn u16s(&mut self) -> Result<Vec<u16>, EntryError> {
        let n = self.u64()?;
        let bytes = self.take(n.checked_mul(2).ok_or_else(short)?)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect())
    }
    fn bytes(&mut self) -> Result<Vec<u8>, EntryError> {
        let n = self.u64()?;
        Ok(self.take(n)?.to_vec())
    }
}

const ATTENTION: u8 = 0;
const CONV: u8 = 1;
const DELTA_NET: u8 = 2;

/// Serializes `snapshot` as an entry of the model with `fingerprint`.
pub fn encode(fingerprint: &[u8; 32], snapshot: &StateSnapshot) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.0.extend_from_slice(MAGIC);
    w.u32(FORMAT_VERSION);
    w.0.extend_from_slice(fingerprint);
    w.u64(snapshot.tokens.len());
    for token in &snapshot.tokens {
        w.u32(*token);
    }
    w.u64(snapshot.layers.len());
    for layer in &snapshot.layers {
        match layer {
            LayerSnapshot::Attention(kv) => {
                w.u8(ATTENTION);
                for v in [kv.num_kv_heads, kv.head_dim, kv.len, kv.slots, kv.first] {
                    w.u64(v);
                }
                w.u8(match kv.options.dtype {
                    KvDtype::F32 => 0,
                    KvDtype::Int8 => 1,
                    KvDtype::Int4 => 2,
                });
                w.u64(kv.options.residual);
                w.f32s(&kv.keys);
                w.f32s(&kv.values);
                // Quantized positions: 0 none, 1 int8, 2 int4.
                match (&kv.int8, &kv.int4) {
                    (Some(q), _) => {
                        w.u8(1);
                        for head in 0..q.key_codes.len() {
                            w.bytes(&q.key_codes[head]);
                            w.f32s(&q.key_scales[head]);
                            w.bytes(&q.value_codes[head]);
                            w.f32s(&q.value_scales[head]);
                        }
                    }
                    (None, Some(q)) => {
                        w.u8(2);
                        for head in 0..q.key_codes.len() {
                            w.bytes(&q.key_codes[head]);
                            w.u16s(&q.key_scales[head]);
                            w.bytes(&q.value_codes[head]);
                            w.u16s(&q.value_scales[head]);
                        }
                    }
                    (None, None) => w.u8(0),
                }
            }
            LayerSnapshot::Conv(history) => {
                w.u8(CONV);
                w.f32s(history);
            }
            LayerSnapshot::DeltaNet { conv, state } => {
                w.u8(DELTA_NET);
                w.f32s(conv);
                match state {
                    Some((shape, values)) => {
                        w.u8(1);
                        w.u64(shape[0]);
                        w.u64(shape[1]);
                        w.f32s(values);
                    }
                    None => w.u8(0),
                }
            }
        }
    }
    let crc = crc32fast::hash(&w.0);
    w.u32(crc);
    w.0
}

/// Reads back an entry written by [`encode`] for the model with
/// `fingerprint`, checking its format version, checksum, fingerprint and
/// consistency.
pub fn decode(fingerprint: &[u8; 32], entry: &[u8]) -> Result<StateSnapshot, EntryError> {
    if entry.len() < MAGIC.len() + 4 + 32 + 4 || &entry[..MAGIC.len()] != MAGIC {
        return Err(EntryError::NotAnEntry);
    }
    let mut r = Reader {
        data: entry,
        at: MAGIC.len(),
    };
    let version = r.u32()?;
    if version != FORMAT_VERSION {
        return Err(EntryError::Version(version));
    }
    let (body, crc) = entry.split_at(entry.len() - 4);
    if crc32fast::hash(body) != u32::from_le_bytes([crc[0], crc[1], crc[2], crc[3]]) {
        return Err(EntryError::Checksum);
    }
    if &r.array::<32>()? != fingerprint {
        return Err(EntryError::Fingerprint);
    }
    let mut r = Reader {
        data: body,
        at: r.at,
    };
    let n = r.u64()?;
    let tokens = r
        .take(n.checked_mul(4).ok_or_else(short)?)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let layer_count = r.u64()?;
    let mut layers = Vec::new();
    for _ in 0..layer_count {
        layers.push(match r.u8()? {
            ATTENTION => {
                let [num_kv_heads, head_dim, len, slots, first] =
                    [r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?];
                let dtype = match r.u8()? {
                    0 => KvDtype::F32,
                    1 => KvDtype::Int8,
                    2 => KvDtype::Int4,
                    other => return Err(EntryError::Malformed(format!("KV dtype {other}"))),
                };
                let residual = r.u64()?;
                let keys = r.f32s()?;
                let values = r.f32s()?;
                let (mut int8, mut int4) = (None, None);
                match r.u8()? {
                    0 => {}
                    1 => {
                        let mut q = KvInt8Snapshot::default();
                        for _ in 0..num_kv_heads {
                            q.key_codes.push(r.bytes()?);
                            q.key_scales.push(r.f32s()?);
                            q.value_codes.push(r.bytes()?);
                            q.value_scales.push(r.f32s()?);
                        }
                        int8 = Some(q);
                    }
                    2 => {
                        let mut q = KvInt4Snapshot::default();
                        for _ in 0..num_kv_heads {
                            q.key_codes.push(r.bytes()?);
                            q.key_scales.push(r.u16s()?);
                            q.value_codes.push(r.bytes()?);
                            q.value_scales.push(r.u16s()?);
                        }
                        int4 = Some(Box::new(q));
                    }
                    other => {
                        return Err(EntryError::Malformed(format!(
                            "quantized positions of kind {other}"
                        )));
                    }
                }
                let kv = KvSnapshot {
                    num_kv_heads,
                    head_dim,
                    len,
                    slots,
                    options: KvCacheOptions { dtype, residual },
                    first,
                    keys,
                    values,
                    int8,
                    int4,
                };
                kv.validate().map_err(EntryError::Malformed)?;
                if kv.len != n {
                    return Err(EntryError::Malformed(format!(
                        "a KV cache of {} positions in a state of {n}",
                        kv.len
                    )));
                }
                LayerSnapshot::Attention(kv)
            }
            CONV => LayerSnapshot::Conv(r.f32s()?),
            DELTA_NET => {
                let conv = r.f32s()?;
                let state = match r.u8()? {
                    0 => None,
                    _ => {
                        let shape = [r.u64()?, r.u64()?];
                        let values = r.f32s()?;
                        if shape[0].checked_mul(shape[1]) != Some(values.len()) {
                            return Err(EntryError::Malformed(format!(
                                "{} values for a state of {shape:?}",
                                values.len()
                            )));
                        }
                        Some((shape, values))
                    }
                };
                LayerSnapshot::DeltaNet { conv, state }
            }
            other => return Err(EntryError::Malformed(format!("layer kind {other}"))),
        });
    }
    if r.at != body.len() {
        return Err(EntryError::Malformed("trailing bytes".to_owned()));
    }
    Ok(StateSnapshot { tokens, layers })
}

// ---------------------------------------------------------------------------
// Stores
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Lru {
    entries: HashMap<String, (Arc<Vec<u8>>, u64)>,
    bytes: u64,
    tick: u64,
}

/// An LRU of entries in memory, at most `max_bytes` in all (an entry larger
/// than that is not kept). Clones share the entries, across threads.
#[derive(Clone)]
pub struct MemoryStore {
    inner: Arc<Mutex<Lru>>,
    max_bytes: u64,
}

impl MemoryStore {
    /// An empty store of at most `max_bytes`.
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Lru::default())),
            max_bytes,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Lru> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether an entry is stored under `key`.
    pub fn has(&self, key: &str) -> bool {
        self.lock().entries.contains_key(key)
    }

    /// The entry under `key` (shared, not copied), marked as used.
    pub fn read(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        let mut lru = self.lock();
        lru.tick += 1;
        let tick = lru.tick;
        lru.entries.get_mut(key).map(|(entry, used)| {
            *used = tick;
            Arc::clone(entry)
        })
    }

    /// Stores `entry`, evicting the least recently used entries past the
    /// limit.
    pub fn write(&self, key: &str, entry: Vec<u8>) {
        let size = entry.len() as u64;
        let mut lru = self.lock();
        if let Some((old, _)) = lru.entries.remove(key) {
            lru.bytes -= old.len() as u64;
        }
        if size > self.max_bytes {
            return;
        }
        while lru.bytes + size > self.max_bytes {
            let Some(oldest) = lru
                .entries
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some((old, _)) = lru.entries.remove(&oldest) {
                lru.bytes -= old.len() as u64;
            }
        }
        lru.tick += 1;
        let tick = lru.tick;
        lru.bytes += size;
        lru.entries.insert(key.to_owned(), (Arc::new(entry), tick));
    }

    /// Drops the entry under `key`.
    pub fn delete(&self, key: &str) {
        let mut lru = self.lock();
        if let Some((old, _)) = lru.entries.remove(key) {
            lru.bytes -= old.len() as u64;
        }
    }

    /// Drops every entry.
    pub fn purge(&self) {
        let mut lru = self.lock();
        lru.entries.clear();
        lru.bytes = 0;
    }

    /// Entries and bytes held.
    pub fn stats(&self) -> StoreUsage {
        let lru = self.lock();
        StoreUsage {
            entries: lru.entries.len(),
            bytes: lru.bytes,
            max_bytes: self.max_bytes,
        }
    }
}

impl PrefixStore for MemoryStore {
    fn contains<'a>(&'a self, key: &'a str) -> StoreFuture<'a, bool> {
        Box::pin(std::future::ready(self.has(key)))
    }
    fn get<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<Vec<u8>>> {
        Box::pin(std::future::ready(
            self.read(key).map(|entry| entry.as_ref().clone()),
        ))
    }
    fn put<'a>(&'a self, key: &'a str, entry: Vec<u8>) -> StoreFuture<'a, ()> {
        self.write(key, entry);
        Box::pin(std::future::ready(()))
    }
    fn remove<'a>(&'a self, key: &'a str) -> StoreFuture<'a, ()> {
        self.delete(key);
        Box::pin(std::future::ready(()))
    }
    fn clear(&self) -> StoreFuture<'_, ()> {
        self.purge();
        Box::pin(std::future::ready(()))
    }
    fn usage(&self) -> Option<StoreUsage> {
        Some(self.stats())
    }
    fn max_entry_bytes(&self) -> Option<u64> {
        Some(self.max_bytes)
    }
}

/// A [`MemoryStore`] in front of a slower store (a directory on disk):
/// reads try memory first and copy what the slower store had into memory;
/// writes go to both.
pub struct TieredStore {
    memory: MemoryStore,
    backing: Rc<dyn PrefixStore>,
}

impl TieredStore {
    /// `memory` in front of `backing`.
    pub fn new(memory: MemoryStore, backing: Rc<dyn PrefixStore>) -> Self {
        Self { memory, backing }
    }
}

impl PrefixStore for TieredStore {
    fn contains<'a>(&'a self, key: &'a str) -> StoreFuture<'a, bool> {
        Box::pin(async move { self.memory.has(key) || self.backing.contains(key).await })
    }
    fn get<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<Vec<u8>>> {
        Box::pin(async move {
            if let Some(entry) = self.memory.read(key) {
                return Some(entry.as_ref().clone());
            }
            let entry = self.backing.get(key).await?;
            self.memory.write(key, entry.clone());
            Some(entry)
        })
    }
    fn put<'a>(&'a self, key: &'a str, entry: Vec<u8>) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.memory.write(key, entry.clone());
            self.backing.put(key, entry).await;
        })
    }
    fn remove<'a>(&'a self, key: &'a str) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.memory.delete(key);
            self.backing.remove(key).await;
        })
    }
    fn clear(&self) -> StoreFuture<'_, ()> {
        Box::pin(async move {
            self.memory.purge();
            self.backing.clear().await;
        })
    }
    fn usage(&self) -> Option<StoreUsage> {
        self.backing.usage()
    }
    fn max_entry_bytes(&self) -> Option<u64> {
        let backing = self.backing.max_entry_bytes()?;
        Some(backing.max(self.memory.max_bytes))
    }
}

// ---------------------------------------------------------------------------
// The cache
// ---------------------------------------------------------------------------

/// Counts of a [`PrefixCache`] (shared by its clones).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    /// Lookups that loaded a state.
    pub hits: u64,
    /// Lookups that found nothing usable.
    pub misses: u64,
    /// Prompt tokens loaded instead of computed.
    pub hit_tokens: u64,
    /// States stored.
    pub stored: u64,
    /// Entries rejected (corrupt, another format version or model, not
    /// loadable) and dropped.
    pub rejected: u64,
}

/// A store with the fingerprint of one model configuration and the unit
/// policy; set on a session with
/// [`Session::set_prefix_cache`](crate::Session::set_prefix_cache).
/// Cloning shares the store and the counts.
#[derive(Clone)]
pub struct PrefixCache {
    store: Rc<dyn PrefixStore>,
    fingerprint: [u8; 32],
    block: usize,
    min_tokens: usize,
    stats: Rc<Cell<PrefixCacheStats>>,
}

impl std::fmt::Debug for PrefixCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixCache")
            .field("fingerprint", &hex(&self.fingerprint))
            .field("block", &self.block)
            .field("min_tokens", &self.min_tokens)
            .finish_non_exhaustive()
    }
}

impl PrefixCache {
    /// A cache of the model with `fingerprint` in `store`, with units at
    /// multiples of [`DEFAULT_BLOCK`] tokens from [`DEFAULT_MIN_TOKENS`].
    pub fn new(store: Rc<dyn PrefixStore>, fingerprint: [u8; 32]) -> Self {
        Self {
            store,
            fingerprint,
            block: DEFAULT_BLOCK,
            min_tokens: DEFAULT_MIN_TOKENS,
            stats: Rc::new(Cell::new(PrefixCacheStats::default())),
        }
    }

    /// Stores units at multiples of `block` tokens (at least 1), from
    /// `min_tokens` on.
    pub fn with_units(mut self, block: usize, min_tokens: usize) -> Self {
        self.block = block.max(1);
        self.min_tokens = min_tokens;
        self
    }

    /// The block units are aligned to.
    pub fn block(&self) -> usize {
        self.block
    }

    /// The store.
    pub fn store(&self) -> &Rc<dyn PrefixStore> {
        &self.store
    }

    /// The fingerprint keys are derived from.
    pub fn fingerprint(&self) -> &[u8; 32] {
        &self.fingerprint
    }

    /// Counts so far.
    pub fn stats(&self) -> PrefixCacheStats {
        self.stats.get()
    }

    fn count(&self, f: impl FnOnce(&mut PrefixCacheStats)) {
        let mut stats = self.stats.get();
        f(&mut stats);
        self.stats.set(stats);
    }

    /// The key of the state holding `tokens`.
    pub fn key(&self, tokens: &[u32]) -> String {
        prefix_key(&self.fingerprint, tokens)
    }

    /// Unit lengths worth storing for a prompt of `prompt_len` tokens with
    /// natural boundaries at `marks` (end of the system prompt, of the
    /// history...): each rounded down to the block, and the end of the
    /// prompt (its last position, which the generation runs for its
    /// logits, excluded); only those after `after` (already in the state)
    /// and from the minimum length on. Ascending.
    pub fn units(&self, prompt_len: usize, marks: &[usize], after: usize) -> Vec<usize> {
        let last = prompt_len.saturating_sub(1);
        let mut units: Vec<usize> = marks
            .iter()
            .copied()
            .chain([last])
            .map(|m| m.min(last) / self.block * self.block)
            .filter(|&u| u > after && u >= self.min_tokens.max(1))
            .collect();
        units.sort_unstable();
        units.dedup();
        units
    }

    /// The state of the longest stored unit that is a prefix of `prompt`,
    /// longer than `after` tokens and shorter than the prompt, as a state
    /// of `capacity` positions. Entries that cannot be loaded are dropped
    /// from the store and the next shorter unit tried.
    pub async fn lookup<B: Backend>(
        &self,
        model: &TextModel<B>,
        prompt: &[u32],
        after: usize,
        capacity: usize,
    ) -> Option<State<B>> {
        let last = prompt.len().saturating_sub(1);
        let lens: Vec<usize> = (1..=last / self.block)
            .map(|i| i * self.block)
            .filter(|&len| len > after && len >= self.min_tokens.max(1))
            .collect();
        let keys = prefix_keys(&self.fingerprint, prompt, &lens);
        for (&len, key) in lens.iter().zip(&keys).rev() {
            if !self.store.contains(key).await {
                continue;
            }
            let Some(entry) = self.store.get(key).await else {
                continue;
            };
            let loaded = decode(&self.fingerprint, &entry)
                .map_err(|e| e.to_string())
                .and_then(|snapshot| {
                    if snapshot.tokens != prompt[..len] {
                        return Err("the entry holds other tokens".to_owned());
                    }
                    model
                        .import_state(&snapshot, capacity)
                        .map_err(|e| e.to_string())
                });
            match loaded {
                Ok(state) => {
                    self.count(|s| {
                        s.hits += 1;
                        s.hit_tokens += len as u64;
                    });
                    return Some(state);
                }
                Err(_) => {
                    self.count(|s| s.rejected += 1);
                    self.store.remove(key).await;
                }
            }
        }
        self.count(|s| s.misses += 1);
        None
    }

    /// Stores `state` under the key of its tokens, unless already stored.
    /// Returns whether the store holds it afterwards (`false` for states
    /// that cannot be exported, see [`TextModel::export_blocker`], or that
    /// are larger than the store).
    pub async fn save<B: Backend>(&self, model: &TextModel<B>, state: &State<B>) -> bool {
        if state.is_empty() || model.export_blocker(state).is_some() {
            return false;
        }
        let key = self.key(state.tokens());
        if self.store.contains(&key).await {
            return true;
        }
        let least = model.least_exported_bytes(state);
        if self.store.max_entry_bytes().is_some_and(|max| least > max) {
            return false;
        }
        let Ok(snapshot) = model.export_state(state).await else {
            return false;
        };
        self.store
            .put(&key, encode(&self.fingerprint, &snapshot))
            .await;
        self.count(|s| s.stored += 1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> StateSnapshot {
        let kv = KvSnapshot {
            num_kv_heads: 2,
            head_dim: 2,
            len: 3,
            slots: 0,
            options: KvCacheOptions::default(),
            first: 0,
            keys: (0..12).map(|i| i as f32 * 0.5).collect(),
            values: (0..12).map(|i| -(i as f32)).collect(),
            int8: None,
            int4: None,
        };
        StateSnapshot {
            tokens: vec![1, 2, 3],
            layers: vec![
                LayerSnapshot::Attention(kv),
                LayerSnapshot::Conv(vec![1.5, -2.5]),
                LayerSnapshot::DeltaNet {
                    conv: vec![0.0; 3],
                    state: Some(([1, 2], vec![f32::MIN_POSITIVE, -0.0])),
                },
                LayerSnapshot::DeltaNet {
                    conv: vec![],
                    state: None,
                },
            ],
        }
    }

    /// One int8 layer of 33 positions: a quantized group, one f32 position.
    fn int8_snapshot() -> StateSnapshot {
        let kv = KvSnapshot {
            num_kv_heads: 1,
            head_dim: 2,
            len: 33,
            slots: 0,
            options: KvCacheOptions {
                dtype: KvDtype::Int8,
                residual: 0,
            },
            first: 32,
            keys: vec![1.0, 2.0],
            values: vec![3.0, f32::from_bits(0x7fc0_0001)],
            int8: Some(KvInt8Snapshot {
                key_codes: vec![vec![7; 64]],
                key_scales: vec![vec![0.25; 4]],
                value_codes: vec![vec![9; 64]],
                value_scales: vec![vec![0.5; 64]],
            }),
            int4: None,
        };
        StateSnapshot {
            tokens: (0..33).collect(),
            layers: vec![LayerSnapshot::Attention(kv)],
        }
    }

    /// One int4 layer of 33 positions: a quantized group, one f32 position.
    fn int4_snapshot() -> StateSnapshot {
        let kv = KvSnapshot {
            num_kv_heads: 1,
            head_dim: 8,
            len: 33,
            slots: 0,
            options: KvCacheOptions {
                dtype: KvDtype::Int4,
                residual: 0,
            },
            first: 32,
            keys: vec![1.0; 8],
            values: vec![-2.0; 8],
            int8: None,
            int4: Some(Box::new(KvInt4Snapshot {
                key_codes: vec![vec![0x5a; 128]],
                key_scales: vec![(0..16).collect()],
                value_codes: vec![vec![0xa5; 128]],
                value_scales: vec![(64..128).collect()],
            })),
        };
        StateSnapshot {
            tokens: (0..33).collect(),
            layers: vec![LayerSnapshot::Attention(kv)],
        }
    }

    fn bits(s: &StateSnapshot) -> Vec<u32> {
        s.layers
            .iter()
            .flat_map(|l| match l {
                LayerSnapshot::Attention(kv) => kv
                    .keys
                    .iter()
                    .chain(&kv.values)
                    .map(|x| x.to_bits())
                    .collect(),
                LayerSnapshot::Conv(h) => h.iter().map(|x| x.to_bits()).collect(),
                LayerSnapshot::DeltaNet { conv, state } => conv
                    .iter()
                    .chain(state.iter().flat_map(|(_, v)| v))
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
            })
            .collect()
    }

    #[test]
    fn entries_round_trip_bit_for_bit() {
        let fp = fingerprint(&["model", "rev"]);
        let s = snapshot();
        let entry = encode(&fp, &s);
        let back = decode(&fp, &entry).unwrap();
        assert_eq!(back.tokens, s.tokens);
        assert_eq!(bits(&back), bits(&s));
        let s = int8_snapshot();
        let back = decode(&fp, &encode(&fp, &s)).unwrap();
        assert_eq!(bits(&back), bits(&s));
        assert_eq!(
            back.layers.first().and_then(|l| match l {
                LayerSnapshot::Attention(kv) => kv.int8.clone(),
                _ => None,
            }),
            match &s.layers[0] {
                LayerSnapshot::Attention(kv) => kv.int8.clone(),
                _ => None,
            }
        );
        let s = int4_snapshot();
        let back = decode(&fp, &encode(&fp, &s)).unwrap();
        assert_eq!(back.layers.len(), 1);
        match (&back.layers[0], &s.layers[0]) {
            (LayerSnapshot::Attention(a), LayerSnapshot::Attention(b)) => assert_eq!(a, b),
            _ => panic!("not an attention layer"),
        }
    }

    #[test]
    fn corruption_versions_and_other_models_are_rejected() {
        let fp = fingerprint(&["model", "rev"]);
        let entry = encode(&fp, &snapshot());
        // Every single flipped byte is caught.
        for i in 0..entry.len() {
            let mut bad = entry.clone();
            bad[i] ^= 0x40;
            assert!(decode(&fp, &bad).is_err(), "byte {i}");
        }
        // Truncated.
        for len in [0, 10, entry.len() / 2, entry.len() - 1] {
            assert!(decode(&fp, &entry[..len]).is_err());
        }
        // Another format version (with a valid checksum).
        let mut other = entry[..entry.len() - 4].to_vec();
        other[8..12].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
        let crc = crc32fast::hash(&other);
        other.extend_from_slice(&crc.to_le_bytes());
        assert_eq!(
            decode(&fp, &other),
            Err(EntryError::Version(FORMAT_VERSION + 1))
        );
        // Another model.
        let other_fp = fingerprint(&["model", "other rev"]);
        assert_eq!(decode(&other_fp, &entry), Err(EntryError::Fingerprint));
    }

    #[test]
    fn keys_depend_on_the_fingerprint_and_every_token() {
        let fp = fingerprint(&["a"]);
        let tokens: Vec<u32> = (0..200).collect();
        let keys = prefix_keys(&fp, &tokens, &[64, 128, 192]);
        assert_eq!(keys[1], prefix_key(&fp, &tokens[..128]));
        assert_eq!(keys[1].len(), 64);
        let mut changed = tokens.clone();
        changed[100] = 7;
        assert_ne!(prefix_key(&fp, &changed[..128]), keys[1]);
        assert_eq!(prefix_key(&fp, &changed[..64]), keys[0]);
        assert_ne!(prefix_key(&fingerprint(&["b"]), &tokens[..64]), keys[0]);
        // Parts are delimited: ["ab"] is not ["a", "b"].
        assert_ne!(fingerprint(&["ab"]), fingerprint(&["a", "b"]));
    }

    #[test]
    fn units_are_block_aligned_and_after_the_cached_prefix() {
        let store: Rc<dyn PrefixStore> = Rc::new(MemoryStore::new(1 << 20));
        let cache = PrefixCache::new(store, fingerprint(&["m"])).with_units(64, 128);
        assert_eq!(cache.units(1000, &[300, 700], 0), vec![256, 640, 960]);
        assert_eq!(cache.units(1000, &[300, 700], 256), vec![640, 960]);
        // Too short, or the end of the prompt on a block boundary.
        assert_eq!(cache.units(100, &[50], 0), Vec::<usize>::new());
        assert_eq!(cache.units(257, &[], 0), vec![256]);
        assert_eq!(cache.units(256, &[], 0), vec![192]);
    }

    #[test]
    fn the_memory_store_evicts_the_least_recently_used() {
        let store = MemoryStore::new(100);
        store.write("a", vec![0; 40]);
        store.write("b", vec![0; 40]);
        assert!(store.read("a").is_some()); // "b" is now the oldest
        store.write("c", vec![0; 40]);
        assert!(store.has("a") && !store.has("b") && store.has("c"));
        assert_eq!(store.stats().bytes, 80);
        store.write("big", vec![0; 101]);
        assert!(!store.has("big"));
        store.delete("a");
        assert_eq!(store.stats().entries, 1);
        store.purge();
        assert_eq!(
            store.stats(),
            StoreUsage {
                entries: 0,
                bytes: 0,
                max_bytes: 100
            }
        );
    }
}
