//! The local model cache.
//!
//! ```text
//! <root>/
//!   <org>/<name>/
//!     refs/<revision>              commit sha the branch or tag resolved to
//!     defaults/<sha>               GGUF file the commit runs when none is named
//!     <sha>/                       one directory per commit
//!       config.json, tokenizer.json, model.safetensors, ...
//!       <file>.incomplete          a download in progress (resumable)
//!       .webslm-manifest.json      written last: the snapshot is complete
//!       quantized/<format>/weights.webslmq   converted weights (see `quantized`)
//!     .lock                        held while a pull writes into the repo
//! ```
//!
//! `<root>` is `$WEBSLM_CACHE_DIR`, else the OS cache directory:
//! `~/Library/Caches/webslm` on macOS, `$XDG_CACHE_HOME/webslm` or
//! `~/.cache/webslm` elsewhere.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use webslm_core::checkpoint::{INDEX_FILE, is_gguf_file};
use webslm_core::hub::{
    RepoFile, RepoRef, WeightFiles, is_commit_sha, needed_files_for, pick_gguf,
};

use crate::{HubError, Result, io_error};

/// Name of the file that marks a complete snapshot.
pub const MANIFEST_FILE: &str = ".webslm-manifest.json";

/// Suffix of partial downloads.
pub(crate) const PARTIAL_SUFFIX: &str = ".incomplete";

/// What a complete snapshot holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// `org/name`.
    pub repo: String,
    /// The revision that was asked for (`main`, a tag, a sha).
    pub revision: String,
    /// The commit.
    pub sha: String,
    /// Downloaded files with their verified size and hash.
    pub files: Vec<RepoFile>,
    /// When the pull finished, in seconds since the Unix epoch.
    pub created_unix: u64,
}

impl Manifest {
    /// Total size of the files.
    pub fn bytes(&self) -> u64 {
        self.files.iter().filter_map(|f| f.size).sum()
    }

    /// Whether `file` is one of the files.
    pub fn has(&self, file: &str) -> bool {
        self.files.iter().any(|f| f.name == file)
    }

    /// The GGUF file the snapshot runs when none is named: its preferred one
    /// ([`pick_gguf`]), `None` with safetensors weights or no GGUF file.
    pub fn gguf(&self) -> Option<String> {
        let names: Vec<String> = self.files.iter().map(|f| f.name.clone()).collect();
        if names.iter().any(|n| n.ends_with(".safetensors")) {
            return None;
        }
        pick_gguf(&names)
    }
}

/// A complete snapshot in the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    /// Directory holding the files, usable as a `LocalDirSource`.
    pub dir: PathBuf,
    /// Its manifest.
    pub manifest: Manifest,
}

/// One commit directory of a cached repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedSnapshot {
    /// The commit.
    pub sha: String,
    /// Bytes on disk, partial downloads included.
    pub bytes: u64,
    /// The manifest, when the snapshot is complete.
    pub manifest: Option<Manifest>,
}

/// A repository in the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedModel {
    /// `org/name`.
    pub repo: String,
    /// `(revision, sha)` pointers.
    pub refs: Vec<(String, String)>,
    /// Commit directories.
    pub snapshots: Vec<CachedSnapshot>,
}

impl CachedModel {
    /// Bytes on disk.
    pub fn bytes(&self) -> u64 {
        self.snapshots.iter().map(|s| s.bytes).sum()
    }
}

/// The model cache directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cache {
    root: PathBuf,
}

/// The OS cache directory for webslm (without `WEBSLM_CACHE_DIR`).
pub fn default_root() -> Option<PathBuf> {
    let home = std::env::home_dir().filter(|h| !h.as_os_str().is_empty());
    if cfg!(target_os = "macos") {
        return Some(home?.join("Library").join("Caches").join("webslm"));
    }
    if cfg!(windows)
        && let Some(local) = std::env::var_os("LOCALAPPDATA")
    {
        return Some(PathBuf::from(local).join("webslm").join("cache"));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|x| Path::new(x).is_absolute()) {
        return Some(PathBuf::from(xdg).join("webslm"));
    }
    Some(home?.join(".cache").join("webslm"))
}

fn dir_size(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_size(&e.path()),
            Ok(_) => e.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .sum()
}

impl Cache {
    /// A cache rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// `$WEBSLM_CACHE_DIR`, else the OS cache directory.
    pub fn from_env() -> Result<Self> {
        if let Some(dir) = std::env::var_os("WEBSLM_CACHE_DIR").filter(|d| !d.is_empty()) {
            return Ok(Self::new(dir));
        }
        default_root().map(Self::new).ok_or_else(|| HubError::Io {
            path: "cache directory".to_owned(),
            source: std::io::Error::other("cannot find the home directory; set WEBSLM_CACHE_DIR"),
        })
    }

    /// The root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `<root>/<org>/<name>`.
    pub fn repo_dir(&self, repo: &str) -> PathBuf {
        let mut dir = self.root.clone();
        dir.extend(repo.split('/'));
        dir
    }

    /// `<root>/<org>/<name>/<sha>`.
    pub fn snapshot_dir(&self, repo: &str, sha: &str) -> PathBuf {
        self.repo_dir(repo).join(sha)
    }

    /// Where the converted weights of `repo@sha` in `format` are cached
    /// (see [`crate::QuantizedWeights`]).
    pub fn quantized_dir(&self, repo: &str, sha: &str, format: &str) -> PathBuf {
        self.snapshot_dir(repo, sha).join("quantized").join(format)
    }

    fn ref_path(&self, repo: &str, revision: &str) -> PathBuf {
        let mut path = self.repo_dir(repo).join("refs");
        path.extend(revision.split('/'));
        path
    }

    /// The commit `revision` resolved to at the last pull.
    pub fn read_ref(&self, repo: &str, revision: &str) -> Option<String> {
        if is_commit_sha(revision) {
            return Some(revision.to_owned());
        }
        let sha = fs::read_to_string(self.ref_path(repo, revision)).ok()?;
        let sha = sha.trim();
        is_commit_sha(sha).then(|| sha.to_owned())
    }

    /// Records that `revision` points to `sha` (nothing to record when the
    /// revision is the sha itself).
    pub fn write_ref(&self, repo: &str, revision: &str, sha: &str) -> Result<()> {
        if revision == sha {
            return Ok(());
        }
        let path = self.ref_path(repo, revision);
        write_atomic(&path, sha.as_bytes())
    }

    /// The manifest of a complete snapshot: `None` when one of its files is
    /// gone or does not have its size any more.
    pub fn manifest(&self, repo: &str, sha: &str) -> Option<Manifest> {
        let manifest = self.recorded_manifest(repo, sha)?;
        let dir = self.snapshot_dir(repo, sha);
        manifest
            .files
            .iter()
            .all(|file| is_intact(&dir, file))
            .then_some(manifest)
    }

    /// The manifest as the last pull wrote it, whatever became of its files.
    pub(crate) fn recorded_manifest(&self, repo: &str, sha: &str) -> Option<Manifest> {
        let bytes = fs::read(self.snapshot_dir(repo, sha).join(MANIFEST_FILE)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    fn default_path(&self, repo: &str, sha: &str) -> PathBuf {
        self.repo_dir(repo).join("defaults").join(sha)
    }

    /// Records which GGUF file `repo@sha` runs when none is named, from the
    /// repository's file `names` (nothing to record without GGUF files): a
    /// snapshot holding another one does not say so.
    pub fn record_default(&self, repo: &str, sha: &str, names: &[String]) -> Result<()> {
        if !names.iter().any(|n| is_gguf_file(n)) {
            return Ok(());
        }
        let default = match needed_files_for(names, None) {
            Ok((_, WeightFiles::Files(files))) => files
                .into_iter()
                .find(|f| is_gguf_file(f))
                .unwrap_or_default(),
            _ => String::new(),
        };
        let path = self.default_path(repo, sha);
        if fs::read_to_string(&path).is_ok_and(|known| known == default) {
            return Ok(());
        }
        write_atomic(&path, default.as_bytes())
    }

    /// The GGUF file [`Cache::record_default`] recorded for `repo@sha`,
    /// empty when the commit runs other weights.
    pub fn recorded_default(&self, repo: &str, sha: &str) -> Option<String> {
        fs::read_to_string(self.default_path(repo, sha)).ok()
    }

    /// Whether the snapshot holds the weights its repository runs when no
    /// file is named, rather than only a GGUF file someone named; `None` when
    /// the cache does not know.
    pub fn holds_default(&self, manifest: &Manifest) -> Option<bool> {
        if manifest.gguf().is_none() {
            return Some(true);
        }
        let default = self.recorded_default(&manifest.repo, &manifest.sha)?;
        Some(manifest.has(&default))
    }

    pub(crate) fn write_manifest(&self, manifest: &Manifest) -> Result<()> {
        let path = self
            .snapshot_dir(&manifest.repo, &manifest.sha)
            .join(MANIFEST_FILE);
        let json = serde_json::to_vec_pretty(manifest).map_err(|e| HubError::Io {
            path: path.display().to_string(),
            source: std::io::Error::other(e),
        })?;
        write_atomic(&path, &json)
    }

    /// The complete snapshot `reference` points to, without network access:
    /// its commit if it names one, else the commit its last pull recorded.
    pub fn snapshot(&self, reference: &RepoRef) -> Option<Snapshot> {
        let sha = self.read_ref(&reference.repo, reference.revision())?;
        let manifest = self.manifest(&reference.repo, &sha)?;
        Some(Snapshot {
            dir: self.snapshot_dir(&reference.repo, &sha),
            manifest,
        })
    }

    /// [`Cache::snapshot`] with only the files a run of its weights `file`
    /// reads, which are the ones that must be intact: `None` when `file` is
    /// not in the cache.
    pub(crate) fn snapshot_of_file(&self, reference: &RepoRef, file: &str) -> Option<Snapshot> {
        let sha = self.read_ref(&reference.repo, reference.revision())?;
        let mut manifest = self.recorded_manifest(&reference.repo, &sha)?;
        if !manifest.has(file) {
            return None;
        }
        let weights =
            |name: &str| is_gguf_file(name) || name.ends_with(".safetensors") || name == INDEX_FILE;
        manifest
            .files
            .retain(|f| f.name == file || !weights(&f.name));
        let dir = self.snapshot_dir(&reference.repo, &sha);
        let intact = manifest.files.iter().all(|f| is_intact(&dir, f));
        intact.then_some(Snapshot { dir, manifest })
    }

    /// Every repository in the cache, sorted by name.
    pub fn list(&self) -> Result<Vec<CachedModel>> {
        let mut models = Vec::new();
        let orgs = match fs::read_dir(&self.root) {
            Ok(orgs) => orgs,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(models),
            Err(e) => return Err(io_error(&self.root, e)),
        };
        for org in orgs.flatten().filter(|e| e.path().is_dir()) {
            let Some(org_name) = org.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let Ok(names) = fs::read_dir(org.path()) else {
                continue;
            };
            for name in names.flatten().filter(|e| e.path().is_dir()) {
                let Some(name) = name.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                let repo = format!("{org_name}/{name}");
                if let Some(model) = self.cached_model(&repo) {
                    models.push(model);
                }
            }
        }
        models.sort_by(|a, b| a.repo.cmp(&b.repo));
        Ok(models)
    }

    /// One repository of the cache, if it holds at least one snapshot.
    pub fn cached_model(&self, repo: &str) -> Option<CachedModel> {
        let dir = self.repo_dir(repo);
        let mut snapshots: Vec<CachedSnapshot> = fs::read_dir(&dir)
            .ok()?
            .flatten()
            .filter_map(|e| {
                let sha = e.file_name().to_str()?.to_owned();
                (is_commit_sha(&sha) && e.path().is_dir()).then(|| CachedSnapshot {
                    bytes: dir_size(&e.path()),
                    manifest: self.manifest(repo, &sha),
                    sha,
                })
            })
            .collect();
        if snapshots.is_empty() {
            return None;
        }
        snapshots.sort_by(|a, b| a.sha.cmp(&b.sha));
        let mut refs = Vec::new();
        collect_refs(&dir.join("refs"), "", &mut refs);
        refs.sort();
        Some(CachedModel {
            repo: repo.to_owned(),
            refs,
            snapshots,
        })
    }

    /// Deletes a repository from the cache and returns the bytes freed, or
    /// `None` if it was not cached.
    pub fn remove(&self, repo: &str) -> Result<Option<u64>> {
        let dir = self.repo_dir(repo);
        if !dir.is_dir() {
            return Ok(None);
        }
        let bytes = dir_size(&dir);
        fs::remove_dir_all(&dir).map_err(|e| io_error(&dir, e))?;
        // Drop the organization directory once empty.
        if let Some(org) = dir.parent()
            && org != self.root
        {
            let _ = fs::remove_dir(org);
        }
        Ok(Some(bytes))
    }
}

/// Whether `dir` holds `file` with the size its manifest records.
pub(crate) fn is_intact(dir: &Path, file: &RepoFile) -> bool {
    fs::metadata(dir.join(&file.name))
        .is_ok_and(|m| m.is_file() && file.size.is_none_or(|size| size == m.len()))
}

/// Reads `refs/` recursively (branch names may contain `/`).
fn collect_refs(dir: &Path, prefix: &str, out: &mut Vec<(String, String)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let revision = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if entry.path().is_dir() {
            collect_refs(&entry.path(), &revision, out);
        } else if let Ok(sha) = fs::read_to_string(entry.path())
            && is_commit_sha(sha.trim())
        {
            out.push((revision, sha.trim().to_owned()));
        }
    }
}

/// Names a temporary file: its process, then a number of its own (two
/// threads may write the same file at once).
pub(crate) fn writer_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let next = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{}.{next}", std::process::id())
}

/// Writes `bytes` to `path` through a temporary file and a rename, creating
/// parent directories.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| io_error(parent, e))?;
    }
    let tmp = path.with_extension(format!("{}.tmp", writer_id()));
    fs::write(&tmp, bytes).map_err(|e| io_error(&tmp, e))?;
    fs::rename(&tmp, path).map_err(|e| io_error(path, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("webslm-hub-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    const SHA: &str = "12fd25f77366fa6b3b4b768ec3050bf629380bac";

    #[test]
    fn threads_writing_the_same_file_do_not_fail() {
        let root = temp_root("threads");
        let path = root.join("refs/main");
        let writers: Vec<_> = (0..4)
            .map(|_| {
                let path = path.clone();
                std::thread::spawn(move || {
                    (0..200).try_for_each(|_| write_atomic(&path, SHA.as_bytes()))
                })
            })
            .collect();
        for writer in writers {
            writer.join().unwrap().unwrap();
        }
        assert_eq!(fs::read(&path).unwrap(), SHA.as_bytes());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn refs_manifests_and_listing() {
        let root = temp_root("cache");
        let cache = Cache::new(&root);
        assert!(cache.list().unwrap().is_empty());
        let reference: RepoRef = "Org/Model".parse().unwrap();
        assert!(cache.snapshot(&reference).is_none());

        cache.write_ref("Org/Model", "main", SHA).unwrap();
        cache.write_ref("Org/Model", "refs/pr/1", SHA).unwrap();
        assert_eq!(cache.read_ref("Org/Model", "main").as_deref(), Some(SHA));
        // A sha resolves to itself.
        assert_eq!(cache.read_ref("Org/Model", SHA).as_deref(), Some(SHA));
        // Refs alone do not make a snapshot.
        assert!(cache.snapshot(&reference).is_none());

        let dir = cache.snapshot_dir("Org/Model", SHA);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), b"{}").unwrap();
        // Directory without a manifest: listed as incomplete.
        let listed = cache.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].snapshots[0].manifest.is_none());

        let manifest = Manifest {
            repo: "Org/Model".to_owned(),
            revision: "main".to_owned(),
            sha: SHA.to_owned(),
            files: vec![RepoFile {
                name: "config.json".to_owned(),
                size: Some(2),
                sha256: None,
                blob_id: None,
            }],
            created_unix: 1,
        };
        cache.write_manifest(&manifest).unwrap();
        let snapshot = cache.snapshot(&reference).unwrap();
        assert_eq!(snapshot.dir, dir);
        assert_eq!(snapshot.manifest, manifest);
        assert_eq!(snapshot.manifest.bytes(), 2);

        let listed = cache.list().unwrap();
        assert_eq!(listed[0].repo, "Org/Model");
        assert_eq!(
            listed[0].refs,
            [
                ("main".to_owned(), SHA.to_owned()),
                ("refs/pr/1".to_owned(), SHA.to_owned())
            ]
        );
        assert!(listed[0].bytes() > 2);

        // A file cut short, or gone, makes the snapshot incomplete.
        fs::write(dir.join("config.json"), b"{").unwrap();
        assert!(cache.list().unwrap()[0].snapshots[0].manifest.is_none());
        assert!(cache.snapshot(&reference).is_none());
        fs::remove_file(dir.join("config.json")).unwrap();
        assert!(cache.manifest("Org/Model", SHA).is_none());
        fs::write(dir.join("config.json"), b"{}").unwrap();
        assert_eq!(cache.manifest("Org/Model", SHA), Some(manifest));

        assert!(cache.remove("Org/Model").unwrap().is_some());
        assert!(cache.remove("Org/Model").unwrap().is_none());
        assert!(cache.list().unwrap().is_empty());
        let _ = fs::remove_dir_all(&root);
    }
}
