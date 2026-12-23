//! Downloading a model into the cache.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sha1::Sha1;
use sha2::{Digest, Sha256};
use webslm_core::checkpoint::INDEX_FILE;
use webslm_core::hub::{
    RepoFile, RepoRef, WeightFiles, is_commit_sha, is_safe_file_name, needed_files_for,
    shards_from_index,
};

use crate::cache::{Cache, Manifest, PARTIAL_SUFFIX, Snapshot, is_intact};
use crate::client::{FileHeaders, HubClient};
use crate::{HubError, Result, io_error, offline_mode};

/// Attempts per file when the connection drops (each one resumes).
const ATTEMPTS: usize = 4;

/// Progress of a [`pull`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PullEvent<'a> {
    /// The revision resolved to a commit.
    Resolved { sha: &'a str, files: usize },
    /// A file starts downloading (`resumed_from > 0` when resuming).
    Start {
        file: &'a str,
        size: Option<u64>,
        resumed_from: u64,
    },
    /// Bytes of `file` on disk so far.
    Progress { file: &'a str, bytes: u64 },
    /// A file is downloaded and verified.
    Done { file: &'a str },
    /// The connection dropped; the download resumes.
    Retry { file: &'a str, error: String },
}

/// Holds an exclusive lock on a repository directory while pulling, so two
/// processes do not write the same partial files.
struct RepoLock(File);

impl RepoLock {
    fn acquire(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
        let path = dir.join(".lock");
        let file = File::create(&path).map_err(|e| io_error(&path, e))?;
        file.lock().map_err(|e| io_error(&path, e))?;
        Ok(Self(file))
    }
}

impl Drop for RepoLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Hex SHA-256 and git blob SHA-1 of a file.
fn hash_file(path: &Path) -> Result<(String, String, u64)> {
    let mut file = File::open(path).map_err(|e| io_error(path, e))?;
    let len = file.metadata().map_err(|e| io_error(path, e))?.len();
    let mut sha256 = Sha256::new();
    let mut blob = Sha1::new();
    blob.update(format!("blob {len}\0").as_bytes());
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|e| io_error(path, e))?;
        if n == 0 {
            break;
        }
        sha256.update(&buf[..n]);
        blob.update(&buf[..n]);
    }
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    Ok((hex(&sha256.finalize()), hex(&blob.finalize()), len))
}

/// Checks a finished download against the size and hash the Hub announced
/// (the API's LFS SHA-256 or git blob id, else the ETag of the download).
fn verify(path: &Path, expected: &RepoFile, headers: &FileHeaders) -> Result<RepoFile> {
    let (sha256, blob_id, len) = hash_file(path)?;
    let fail = |reason: String| HubError::Integrity {
        file: expected.name.clone(),
        reason,
    };
    if let Some(size) = expected.size.or(headers.size)
        && size != len
    {
        return Err(fail(format!("expected {size} bytes, got {len}")));
    }
    let matches = |h: &str| h.eq_ignore_ascii_case(&sha256) || h.eq_ignore_ascii_case(&blob_id);
    if let Some(want) = &expected.sha256 {
        if !want.eq_ignore_ascii_case(&sha256) {
            return Err(fail(format!("sha256 {sha256}, expected {want}")));
        }
    } else if let Some(want) = &expected.blob_id {
        if !want.eq_ignore_ascii_case(&blob_id) {
            return Err(fail(format!("git blob id {blob_id}, expected {want}")));
        }
    } else if let Some(etag) = &headers.etag
        && etag.len() >= 40
        && !matches(etag)
    {
        return Err(fail(format!("content does not match the ETag {etag}")));
    }
    Ok(RepoFile {
        name: expected.name.clone(),
        size: Some(len),
        sha256: Some(sha256),
        blob_id: Some(blob_id),
    })
}

/// The error of Hub metadata that would write outside the cache.
fn bad_metadata(reason: String) -> HubError {
    webslm_core::Error::InvalidFile {
        file: "Hub API response".to_owned(),
        reason,
    }
    .into()
}

/// Downloads one file into `dir` (resuming a partial download, retrying
/// dropped connections) and verifies it.
fn fetch_file(
    client: &HubClient,
    repo: &str,
    sha: &str,
    dir: &Path,
    file: &RepoFile,
    on_event: &mut dyn FnMut(PullEvent<'_>),
) -> Result<RepoFile> {
    if !is_safe_file_name(&file.name) {
        return Err(bad_metadata(format!("unsafe file name `{}`", file.name)));
    }
    let target = dir.join(&file.name);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| io_error(parent, e))?;
    }
    let partial = dir.join(format!("{}{PARTIAL_SUFFIX}", file.name));
    let resumed_from = fs::metadata(&partial).map_or(0, |m| m.len());
    on_event(PullEvent::Start {
        file: &file.name,
        size: file.size,
        resumed_from,
    });
    let mut restarted = false;
    let mut attempt = 0;
    loop {
        attempt += 1;
        let result = client.download_to(
            repo,
            sha,
            &file.name,
            &partial,
            file.size,
            &mut |bytes, _| {
                on_event(PullEvent::Progress {
                    file: &file.name,
                    bytes,
                })
            },
        );
        let headers = match result {
            Ok(headers) => headers,
            Err(e) if e.is_network() && attempt < ATTEMPTS => {
                on_event(PullEvent::Retry {
                    file: &file.name,
                    error: e.to_string(),
                });
                std::thread::sleep(std::time::Duration::from_secs(attempt as u64));
                continue;
            }
            Err(e) => return Err(e),
        };
        match verify(&partial, file, &headers) {
            Ok(verified) => {
                fs::rename(&partial, &target).map_err(|e| io_error(&target, e))?;
                on_event(PullEvent::Done { file: &file.name });
                return Ok(verified);
            }
            // A stale partial file from another revision: start over once.
            Err(HubError::Integrity { .. }) if !restarted => {
                restarted = true;
                fs::remove_file(&partial).map_err(|e| io_error(&partial, e))?;
            }
            Err(e) => {
                let _ = fs::remove_file(&partial);
                return Err(e);
            }
        }
    }
}

/// Removes a snapshot directory that holds nothing yet (e.g. the first
/// download was refused), so it does not show up as a cached model.
fn remove_if_empty(dir: &Path) {
    let empty = fs::read_dir(dir).is_ok_and(|mut entries| entries.next().is_none());
    if empty {
        let _ = fs::remove_dir(dir);
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Finds a cached snapshot without network access.
pub fn resolve_offline(cache: &Cache, reference: &RepoRef) -> Result<Snapshot> {
    cache
        .snapshot(reference)
        .ok_or_else(|| HubError::NotCached(reference.to_string()))
}

/// Like [`resolve_offline`], for a snapshot that holds `file` when one is
/// named.
fn resolve_offline_file(
    cache: &Cache,
    reference: &RepoRef,
    file: Option<&str>,
) -> Result<Snapshot> {
    match file {
        Some(file) => cache
            .snapshot_of_file(reference, file)
            .ok_or_else(|| HubError::NotCached(format!("{reference} ({file})"))),
        None => resolve_offline(cache, reference),
    }
}

/// Whether a snapshot already holds what a pull wants.
fn covers(manifest: &Manifest, wanted: &[String], weights: &WeightFiles) -> bool {
    let has = |name: &str| manifest.has(name);
    wanted.iter().all(|f| has(f))
        && match weights {
            WeightFiles::Files(files) => files.iter().all(|f| has(f)),
            WeightFiles::FromIndex => has(INDEX_FILE),
        }
}

/// How long a run waits for the Hub to say which file is the default, when it
/// has one in the cache.
const DEFAULT_ANSWER: Duration = Duration::from_secs(10);

/// The cached snapshot that runs what a fresh cache would, and why it may
/// not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedChoice {
    /// The snapshot.
    pub snapshot: Snapshot,
    /// Set when the repository runs another GGUF file, or may: which one is
    /// used instead, and why.
    pub note: Option<String>,
}

/// The cached snapshot that runs `reference`, or its GGUF file `gguf`;
/// `None` when a pull is needed. Without a name, a snapshot that holds only
/// GGUF files is used if it has the one the repository runs by default: when
/// the cache does not know, the Hub is asked (once per commit, no download).
/// If it cannot answer, the file of the cache is used, and the note says so.
pub fn find_cached(
    client: &HubClient,
    cache: &Cache,
    reference: &RepoRef,
    gguf: Option<&str>,
) -> Option<CachedChoice> {
    if let Some(gguf) = gguf {
        let snapshot = cache.snapshot_of_file(reference, gguf)?;
        return Some(CachedChoice {
            snapshot,
            note: None,
        });
    }
    let snapshot = cache.snapshot(reference)?;
    let choice = |note| {
        Some(CachedChoice {
            snapshot: snapshot.clone(),
            note,
        })
    };
    let manifest = &snapshot.manifest;
    if cache.holds_default(manifest) == Some(true) {
        return choice(None);
    }
    let (repo, sha) = (reference.repo.as_str(), manifest.sha.as_str());
    match client.within(DEFAULT_ANSWER).model_info(repo, sha) {
        Ok(info) => {
            let names: Vec<String> = info.files.into_iter().flatten().map(|f| f.name).collect();
            // A cache that cannot be written asks again next time.
            let _ = cache.record_default(repo, sha, &names);
            let default = match needed_files_for(&names, None) {
                Ok((_, WeightFiles::Files(files))) => files.iter().all(|f| manifest.has(f)),
                _ => false,
            };
            default.then(|| choice(None))?
        }
        Err(error) => {
            let used = manifest.gguf().unwrap_or_default();
            let instead = match cache.recorded_default(repo, sha) {
                Some(file) if !file.is_empty() => format!(", not {file}, its default"),
                Some(_) => ", not its default weights".to_owned(),
                None => "; its default may be another file".to_owned(),
            };
            choice(Some(format!(
                "{repo} runs {used}, the GGUF file in the cache{instead} ({error})"
            )))
        }
    }
}

/// Resolves `reference` on the Hub and downloads the files the model needs
/// into the cache, skipping those already there. With the network down
/// (or offline mode on), falls back to the snapshot of the last pull.
/// A repository holding only GGUF files gets its preferred one
/// ([`webslm_core::hub::pick_gguf`]).
pub fn pull(
    client: &HubClient,
    cache: &Cache,
    reference: &RepoRef,
    on_event: &mut dyn FnMut(PullEvent<'_>),
) -> Result<Snapshot> {
    pull_file(client, cache, reference, None, on_event)
}

/// Like [`pull`], with the GGUF file `gguf` of the repository as the
/// weights (and its tokenizer and template files, when it has some). A
/// snapshot can hold several such files: each pull adds its own.
pub fn pull_file(
    client: &HubClient,
    cache: &Cache,
    reference: &RepoRef,
    gguf: Option<&str>,
    on_event: &mut dyn FnMut(PullEvent<'_>),
) -> Result<Snapshot> {
    if offline_mode() {
        return resolve_offline_file(cache, reference, gguf);
    }
    let repo = reference.repo.as_str();
    let info = match client.model_info(repo, reference.revision()) {
        Ok(info) => info,
        Err(e) if e.is_network() => {
            return resolve_offline_file(cache, reference, gguf).map_err(|_| e);
        }
        Err(e) => return Err(e),
    };
    let sha = info
        .sha
        .clone()
        .ok_or_else(|| HubError::RepoNotFound(reference.to_string()))?;
    // It names the snapshot's directory.
    if !is_commit_sha(&sha) {
        return Err(bad_metadata(format!("commit `{sha}` is not a sha")));
    }
    let listed = info.files.clone().unwrap_or_default();
    let names: Vec<String> = listed.iter().map(|f| f.name.clone()).collect();
    let (mut wanted, weights) = needed_files_for(&names, gguf)?;
    cache.record_default(repo, &sha, &names)?;
    if let Some(manifest) = cache.manifest(repo, &sha)
        && covers(&manifest, &wanted, &weights)
    {
        cache.write_ref(repo, reference.revision(), &sha)?;
        return Ok(Snapshot {
            dir: cache.snapshot_dir(repo, &sha),
            manifest,
        });
    }

    let dir = cache.snapshot_dir(repo, &sha);
    let _lock = RepoLock::acquire(&cache.repo_dir(repo))?;
    let existing = cache.manifest(repo, &sha);
    if let Some(manifest) = existing.as_ref()
        && covers(manifest, &wanted, &weights)
    {
        // Another process finished the same pull while we waited.
        cache.write_ref(repo, reference.revision(), &sha)?;
        return Ok(Snapshot {
            dir,
            manifest: manifest.clone(),
        });
    }
    fs::create_dir_all(&dir).map_err(|e| io_error(&dir, e))?;

    let meta = |name: &str| {
        listed
            .iter()
            .find(|f| f.name == name)
            .cloned()
            .unwrap_or(RepoFile {
                name: name.to_owned(),
                size: None,
                sha256: None,
                blob_id: None,
            })
    };
    match weights {
        WeightFiles::Files(files) => wanted.extend(files),
        WeightFiles::FromIndex => {
            wanted.push(INDEX_FILE.to_owned());
            // The index is small: fetch it first to learn the shard names.
            let index = fetch_file(client, repo, &sha, &dir, &meta(INDEX_FILE), on_event)?;
            let bytes = fs::read(dir.join(&index.name)).map_err(|e| io_error(&dir, e))?;
            wanted.extend(shards_from_index(&bytes)?);
        }
    }
    on_event(PullEvent::Resolved {
        sha: &sha,
        files: wanted.len(),
    });

    let mut files = Vec::with_capacity(wanted.len());
    for name in &wanted {
        let expected = meta(name);
        let target = dir.join(name);
        // Already downloaded (by an interrupted pull): verify, keep.
        if target.is_file()
            && let Ok(verified) = verify(&target, &expected, &FileHeaders::default())
        {
            files.push(verified);
            continue;
        }
        match fetch_file(client, repo, &sha, &dir, &expected, on_event) {
            Ok(file) => files.push(file),
            Err(e) => {
                remove_if_empty(&dir);
                return Err(e);
            }
        }
    }

    // Files of an earlier pull of this commit (another GGUF file) stay.
    if let Some(existing) = cache.recorded_manifest(repo, &sha) {
        for file in existing.files {
            if is_intact(&dir, &file) && !files.iter().any(|f| f.name == file.name) {
                files.push(file);
            }
        }
    }
    let manifest = Manifest {
        repo: repo.to_owned(),
        revision: reference.revision().to_owned(),
        sha: sha.clone(),
        files,
        created_unix: now_unix(),
    };
    cache.write_manifest(&manifest)?;
    cache.write_ref(repo, reference.revision(), &sha)?;
    Ok(Snapshot { dir, manifest })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_size_and_hashes() {
        let dir = std::env::temp_dir().join(format!("webslm-hub-verify-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        fs::write(&path, b"hello\n").unwrap();
        // `printf 'hello\n' | git hash-object --stdin` and `shasum -a 256`.
        let blob = "ce013625030ba8dba906f756967f9e9ca394464a";
        let sha256 = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03";
        let file = |size, sha256: Option<&str>, blob_id: Option<&str>| RepoFile {
            name: "config.json".to_owned(),
            size,
            sha256: sha256.map(str::to_owned),
            blob_id: blob_id.map(str::to_owned),
        };
        let none = FileHeaders::default();
        let ok = verify(&path, &file(Some(6), None, Some(blob)), &none).unwrap();
        assert_eq!(ok.sha256.as_deref(), Some(sha256));
        assert!(verify(&path, &file(Some(6), Some(sha256), None), &none).is_ok());
        assert!(verify(&path, &file(Some(7), None, None), &none).is_err());
        assert!(verify(&path, &file(None, None, Some(sha256)), &none).is_err());
        assert!(verify(&path, &file(None, Some(blob), None), &none).is_err());
        // Without API hashes the ETag is checked.
        let etag = |e: &str| FileHeaders {
            etag: Some(e.to_owned()),
            size: Some(6),
        };
        assert!(verify(&path, &file(None, None, None), &etag(sha256)).is_ok());
        assert!(verify(&path, &file(None, None, None), &etag(&"0".repeat(64))).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
