//! The prefix KV cache on disk (see `webslm_models::prefix_cache`): one
//! file per entry in a directory, `<cache root>/prefix-kv/<key>.kv` by
//! default, least recently used entries evicted past a size limit.
//!
//! Several processes may share the directory (the command-line tool, the
//! Node addon, servers): entries are written to a temporary file and
//! renamed into place, so that a reader never sees half an entry, and the
//! size limit is enforced by listing the directory after each write. A
//! read touches the file's modification time, which orders the eviction.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use std::rc::Rc;

use webslm_models::LanguageModel;
use webslm_models::prefix_cache::{
    MemoryStore, PrefixCache, PrefixStore, StoreFuture, StoreUsage, TieredStore,
};
use webslm_ops::Backend;

use crate::load::{LoadRequest, Loaded};

/// Default size limit of the directory: 4 GB.
pub const DEFAULT_DISK_BYTES: u64 = 4_000_000_000;

/// Default size limit of an in-memory prefix cache: 256 MB, which counts
/// toward the memory of the process (a server in a small container holds
/// its models too).
pub const DEFAULT_MEMORY_BYTES: u64 = 256_000_000;

const SUFFIX: &str = ".kv";
const TEMP_SUFFIX: &str = ".tmp";

/// `<cache root>/prefix-kv`: `$WEBSLM_CACHE_DIR/prefix-kv`, else under the
/// OS cache directory.
pub fn default_dir() -> Option<PathBuf> {
    webslm_hub::Cache::from_env()
        .ok()
        .map(|cache| cache.root().join("prefix-kv"))
}

/// A directory of prefix cache entries, at most `max_bytes` in all.
#[derive(Debug, Clone)]
pub struct DiskStore {
    dir: PathBuf,
    max_bytes: u64,
}

/// Keys are SHA-256 digests in lowercase hex
/// (`webslm_models::prefix_cache`): never a path.
fn valid(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// What a file of the directory is, by its name. The directory may be one the
/// user chose (`--prefix-cache-dir`): anything else in it is theirs, and is
/// neither counted nor removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OwnFile {
    /// `<key>.kv`.
    Entry,
    /// `<key>.<process>.<time>.tmp`, or `<key>.<time>-<random>.tmp` of the
    /// npm package, which shares the directory.
    Temporary,
}

fn own_file(name: &str) -> Option<OwnFile> {
    let (key, rest) = name.split_once('.')?;
    if !valid(key) {
        return None;
    }
    if rest == "kv" {
        return Some(OwnFile::Entry);
    }
    let writer = rest.strip_suffix(TEMP_SUFFIX)?;
    let (first, second) = writer.split_once(['.', '-'])?;
    let named = |s: &str, base: u32| !s.is_empty() && s.chars().all(|c| c.is_digit(base));
    (named(first, 10) && named(second, 36)).then_some(OwnFile::Temporary)
}

impl DiskStore {
    /// A store in `dir` (created on the first write).
    pub fn new(dir: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            dir: dir.into(),
            max_bytes,
        }
    }

    /// The directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, key: &str) -> Option<PathBuf> {
        valid(key).then(|| self.dir.join(format!("{key}{SUFFIX}")))
    }

    /// Entries with their size and last use, oldest first; also removes
    /// temporary files left by writers that died over an hour ago.
    fn entries(&self) -> Vec<(PathBuf, u64, SystemTime)> {
        let Ok(dir) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let now = SystemTime::now();
        let mut entries = Vec::new();
        for entry in dir.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            match own_file(name) {
                Some(OwnFile::Temporary) => {
                    let age = now.duration_since(modified).unwrap_or_default();
                    if age > Duration::from_secs(3600) {
                        let _ = fs::remove_file(&path);
                    }
                }
                Some(OwnFile::Entry) if meta.is_file() => {
                    entries.push((path, meta.len(), modified));
                }
                _ => {}
            }
        }
        entries.sort_by_key(|(_, _, modified)| *modified);
        entries
    }

    /// Whether an entry is stored under `key`.
    pub fn has(&self, key: &str) -> bool {
        self.path(key).is_some_and(|p| p.is_file())
    }

    /// The entry under `key`, marked as used.
    pub fn read(&self, key: &str) -> Option<Vec<u8>> {
        let path = self.path(key)?;
        let bytes = fs::read(&path).ok()?;
        if let Ok(file) = fs::File::options().append(true).open(&path) {
            let _ = file.set_modified(SystemTime::now());
        }
        Some(bytes)
    }

    /// Stores `entry` under `key`, then evicts the least recently used
    /// entries past the limit. Errors are ignored (a miss next time).
    pub fn write(&self, key: &str, entry: &[u8]) {
        let Some(path) = self.path(key) else {
            return;
        };
        if entry.len() as u64 > self.max_bytes || fs::create_dir_all(&self.dir).is_err() {
            return;
        }
        let temp = self.dir.join(format!(
            "{key}.{}.{}{TEMP_SUFFIX}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        if fs::write(&temp, entry).is_err() || fs::rename(&temp, &path).is_err() {
            let _ = fs::remove_file(&temp);
            return;
        }
        self.evict(Some(&path));
    }

    /// Removes the oldest entries until the directory fits the limit,
    /// never `keep` (the entry just written).
    fn evict(&self, keep: Option<&Path>) {
        let entries = self.entries();
        let mut total: u64 = entries.iter().map(|(_, len, _)| len).sum();
        for (path, len, _) in entries {
            if total <= self.max_bytes {
                break;
            }
            if Some(path.as_path()) == keep {
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                total -= len;
            }
        }
    }

    /// Drops the entry under `key`.
    pub fn delete(&self, key: &str) {
        if let Some(path) = self.path(key) {
            let _ = fs::remove_file(path);
        }
    }

    /// Drops every entry; returns the entries and bytes removed.
    pub fn purge(&self) -> StoreUsage {
        let mut removed = StoreUsage {
            max_bytes: self.max_bytes,
            ..StoreUsage::default()
        };
        for (path, len, _) in self.entries() {
            if fs::remove_file(&path).is_ok() {
                removed.entries += 1;
                removed.bytes += len;
            }
        }
        removed
    }

    /// Entries and bytes held.
    pub fn stats(&self) -> StoreUsage {
        let entries = self.entries();
        StoreUsage {
            entries: entries.len(),
            bytes: entries.iter().map(|(_, len, _)| len).sum(),
            max_bytes: self.max_bytes,
        }
    }
}

impl PrefixStore for DiskStore {
    fn contains<'a>(&'a self, key: &'a str) -> StoreFuture<'a, bool> {
        Box::pin(std::future::ready(self.has(key)))
    }
    fn get<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<Vec<u8>>> {
        Box::pin(std::future::ready(self.read(key)))
    }
    fn put<'a>(&'a self, key: &'a str, entry: Vec<u8>) -> StoreFuture<'a, ()> {
        self.write(key, &entry);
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

/// Where a prefix cache keeps its entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreSpec {
    /// In memory, at most this many bytes.
    Memory(u64),
    /// In a directory, at most `max_bytes`.
    Disk { dir: PathBuf, max_bytes: u64 },
    /// In memory (`memory_bytes`) in front of a directory.
    Tiered {
        memory_bytes: u64,
        dir: PathBuf,
        disk_bytes: u64,
    },
}

/// A store shared by threads (each model of a server runs on its own):
/// clones share the entries and the size limits.
#[derive(Clone)]
pub struct SharedStore {
    memory: Option<MemoryStore>,
    disk: Option<DiskStore>,
}

impl std::fmt::Debug for SharedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedStore")
            .field("memory", &self.memory.as_ref().map(MemoryStore::stats))
            .field("disk", &self.disk.as_ref().map(DiskStore::dir))
            .finish()
    }
}

impl SharedStore {
    /// Opens the store `spec` describes.
    pub fn open(spec: &StoreSpec) -> Self {
        match spec {
            StoreSpec::Memory(max_bytes) => Self {
                memory: Some(MemoryStore::new(*max_bytes)),
                disk: None,
            },
            StoreSpec::Disk { dir, max_bytes } => Self {
                memory: None,
                disk: Some(DiskStore::new(dir, *max_bytes)),
            },
            StoreSpec::Tiered {
                memory_bytes,
                dir,
                disk_bytes,
            } => Self {
                memory: Some(MemoryStore::new(*memory_bytes)),
                disk: Some(DiskStore::new(dir, *disk_bytes)),
            },
        }
    }

    /// The store, for one thread.
    pub fn local(&self) -> Rc<dyn PrefixStore> {
        match (&self.memory, &self.disk) {
            (Some(memory), Some(disk)) => {
                Rc::new(TieredStore::new(memory.clone(), Rc::new(disk.clone())))
            }
            (Some(memory), None) => Rc::new(memory.clone()),
            (None, Some(disk)) => Rc::new(disk.clone()),
            (None, None) => Rc::new(MemoryStore::new(0)),
        }
    }

    /// Entries and bytes in memory and on disk.
    pub fn usage(&self) -> (Option<StoreUsage>, Option<StoreUsage>) {
        (
            self.memory.as_ref().map(MemoryStore::stats),
            self.disk.as_ref().map(DiskStore::stats),
        )
    }
}

/// Opens the store `spec` describes, for this thread.
pub fn open_store(spec: &StoreSpec) -> Rc<dyn PrefixStore> {
    SharedStore::open(spec).local()
}

/// A prefix cache of `lm` in `store`, its fingerprint made of `parts`
/// (see [`fingerprint_parts`]) and what the model knows.
pub fn prefix_cache<B: Backend>(
    lm: &LanguageModel<B>,
    parts: &[String],
    store: Rc<dyn PrefixStore>,
) -> PrefixCache {
    PrefixCache::new(store, lm.prefix_fingerprint(parts))
}

/// What the fingerprint of a natively loaded model is made of, besides
/// what the model knows itself
/// (`LanguageModel::prefix_fingerprint`): the checkpoint (its path, and
/// the size and modification time of every weight file: a Hub snapshot's
/// path holds its commit), the weight format, activations, deterministic
/// kernels, the adapter, and the device with its kernel set (not its
/// thread count, which never changes results).
pub fn fingerprint_parts(request: &LoadRequest, loaded: &Loaded) -> Vec<String> {
    let dir = fs::canonicalize(&request.dir).unwrap_or_else(|_| request.dir.clone());
    let mut parts = vec![format!("checkpoint={}", dir.display())];
    let weights: Vec<PathBuf> = if dir.is_file() {
        vec![dir.clone()]
    } else {
        let mut files: Vec<PathBuf> = fs::read_dir(&dir)
            .map(|d| {
                d.flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.extension()
                            .is_some_and(|e| e == "safetensors" || e == "gguf")
                    })
                    .collect()
            })
            .unwrap_or_default();
        files.sort();
        files
    };
    for file in weights {
        if let Ok(meta) = fs::metadata(&file) {
            let modified = meta
                .modified()
                .ok()
                .and_then(|m| m.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            parts.push(format!(
                "weights={} {} {modified}",
                file.file_name().unwrap_or_default().to_string_lossy(),
                meta.len()
            ));
        }
    }
    parts.push(format!(
        "format={:?} activations={:?} deterministic={}",
        loaded.format, request.activations, request.deterministic
    ));
    if let Some(adapter) = &request.adapter {
        parts.push(format!("adapter={adapter:?}"));
    }
    parts.push(format!("device={}", device_kind(&loaded.device)));
    parts
}

/// `"cpu (neon-dotprod, 10 threads)"` without the thread count.
fn device_kind(device: &str) -> &str {
    match device.rfind(", ") {
        Some(at) if device.ends_with(" threads)") => &device[..at],
        _ => device,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("webslm-prefix-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    /// A key as `prefix_cache` makes them: 64 hexadecimal digits.
    fn key(digit: char) -> String {
        digit.to_string().repeat(64)
    }

    fn set_age(path: &Path, age: Duration) {
        fs::File::options()
            .append(true)
            .open(path)
            .unwrap()
            .set_modified(SystemTime::now() - age)
            .unwrap();
    }

    #[test]
    fn entries_are_stored_read_and_evicted_oldest_first() {
        let dir = temp_dir("evict");
        let store = DiskStore::new(&dir, 250);
        let [a, b, c, d] = ['a', 'b', 'c', 'd'].map(key);
        assert!(!store.has(&a));
        store.write(&a, &[1; 100]);
        store.write(&b, &[2; 100]);
        assert_eq!(store.read(&a).unwrap(), vec![1; 100]);
        // Order by modification time, which has a coarse resolution on
        // some file systems: make `b` clearly the oldest.
        set_age(&dir.join(format!("{b}.kv")), Duration::from_secs(60));
        store.write(&c, &[3; 100]);
        assert!(store.has(&a) && !store.has(&b) && store.has(&c));
        assert_eq!(store.stats().entries, 2);
        assert_eq!(store.stats().bytes, 200);
        // Too large for the limit: not kept.
        store.write(&d, &[4; 300]);
        assert!(!store.has(&d));
        // Keys are never paths.
        store.write("../x", &[5]);
        assert!(!store.has("../x") && store.read("../x").is_none());
        store.delete(&a);
        assert!(!store.has(&a));
        assert_eq!(store.purge().entries, 1);
        assert_eq!(store.stats().entries, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn files_of_others_are_neither_counted_nor_removed() {
        let dir = temp_dir("others");
        fs::create_dir_all(&dir).unwrap();
        let k = key('a');
        let theirs = [
            "notes.tmp".to_owned(),
            "export.123.456.tmp".to_owned(),
            "table.kv".to_owned(),
            "abc.kv".to_owned(),
            ".kv".to_owned(),
            // Not `A`: some file systems ignore the case of names.
            format!("{}.kv", "C".repeat(64)),
            format!("{k}0.kv"),
            format!("{k}.kv.tmp"),
            format!("{k}.draft.tmp"),
            format!("{k}.tmp"),
            format!("{k}.txt"),
        ];
        let own_temporaries = [format!("{k}.12.3456.tmp"), format!("{k}.1766-0fz9.tmp")];
        for name in theirs.iter().chain(&own_temporaries) {
            fs::write(dir.join(name), [0; 100]).unwrap();
            set_age(&dir.join(name), Duration::from_secs(7200));
        }
        let recent = format!("{k}.12.7890.tmp");
        fs::write(dir.join(&recent), [0; 100]).unwrap();

        let store = DiskStore::new(&dir, 150);
        store.write(&k, &[1; 100]);
        store.write(&key('b'), &[2; 100]);
        assert!(!store.has(&k) && store.has(&key('b')));
        assert_eq!((store.stats().entries, store.stats().bytes), (1, 100));
        assert_eq!(store.purge().entries, 1);
        let mut left: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        let mut expected = theirs.to_vec();
        expected.push(recent);
        expected.sort();
        assert_eq!(left, expected);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn thread_counts_are_not_part_of_the_device() {
        assert_eq!(
            device_kind("cpu (neon-dotprod, 10 threads)"),
            "cpu (neon-dotprod"
        );
        assert_eq!(
            device_kind("gpu (Apple M5, Metal)"),
            "gpu (Apple M5, Metal)"
        );
    }
}
