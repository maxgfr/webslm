//! HTTP access to the Hub: metadata, search and resumable downloads.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use webslm_core::hub::{self, ModelInfo};

use crate::{HubError, Result, io_error};

/// The public Hub.
pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// The only host the token is sent to.
const TOKEN_HOST: &str = "huggingface.co";

/// Redirect hops followed before giving up.
const MAX_REDIRECTS: usize = 10;

/// Largest JSON response read into memory (big repositories list thousands
/// of files).
const MAX_JSON_BYTES: u64 = 64 << 20;

/// Largest range [`HubClient::read_range`] reads (safetensors headers are
/// at most a few MiB).
pub const MAX_RANGE_BYTES: u64 = 100 << 20;

/// A Hugging Face access token. `Debug` never prints it.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(String);

impl Token {
    /// Wraps a token string (whitespace is trimmed).
    pub fn new(token: impl AsRef<str>) -> Option<Self> {
        let token = token.as_ref().trim();
        (!token.is_empty()).then(|| Self(token.to_owned()))
    }

    fn header(&self) -> String {
        format!("Bearer {}", self.0)
    }
}

impl std::fmt::Debug for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Token(***)")
    }
}

/// Finds the Hugging Face token: `HF_TOKEN`, else the file `hf auth login`
/// writes (`$HF_TOKEN_PATH`, `$HF_HOME/token`, or
/// `~/.cache/huggingface/token`).
pub fn read_token() -> Option<Token> {
    if let Some(token) = std::env::var("HF_TOKEN").ok().and_then(Token::new) {
        return Some(token);
    }
    let path = if let Some(path) = std::env::var_os("HF_TOKEN_PATH") {
        PathBuf::from(path)
    } else if let Some(home) = std::env::var_os("HF_HOME") {
        PathBuf::from(home).join("token")
    } else {
        std::env::home_dir()?
            .join(".cache")
            .join("huggingface")
            .join("token")
    };
    std::fs::read_to_string(path).ok().and_then(Token::new)
}

/// Host of an absolute `http(s)://` URL, without port or credentials.
fn host_of(url: &str) -> Option<&str> {
    let rest = url.split_once("://")?.1;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host = authority.rsplit('@').next()?;
    Some(host.split(':').next().unwrap_or(host))
}

/// Resolves a `Location` header against the URL that returned it.
fn join_location(base: &str, location: &str) -> String {
    if location.contains("://") {
        return location.to_owned();
    }
    let (scheme, rest) = base.split_once("://").unwrap_or(("https", base));
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    if location.starts_with('/') {
        format!("{scheme}://{authority}{location}")
    } else {
        // Relative to the current directory: rare, but valid.
        let path = &rest[authority.len()..];
        let dir = path.rsplit_once('/').map_or("", |(d, _)| d);
        format!("{scheme}://{authority}{dir}/{location}")
    }
}

/// Headers kept from the Hub's answer to a download request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FileHeaders {
    /// `X-Linked-Etag` (LFS files) or `ETag`, without quotes: the LFS
    /// SHA-256 or the git blob id.
    pub etag: Option<String>,
    /// `X-Linked-Size`, the full size of the file.
    pub size: Option<u64>,
}

fn clean_etag(value: &str) -> String {
    value
        .trim()
        .trim_start_matches("W/")
        .trim_matches('"')
        .to_owned()
}

/// Blocking Hub client.
#[derive(Debug, Clone)]
pub struct HubClient {
    endpoint: String,
    token: Option<Token>,
    agent: ureq::Agent,
}

impl HubClient {
    /// A client for `endpoint` (e.g. [`DEFAULT_ENDPOINT`]). The token, if
    /// any, is only sent to `huggingface.co`.
    pub fn new(endpoint: impl Into<String>, token: Option<Token>) -> Self {
        Self {
            endpoint: endpoint.into().trim_end_matches('/').to_owned(),
            token,
            agent: Self::agent(None),
        }
    }

    fn agent(limit: Option<Duration>) -> ureq::Agent {
        ureq::Agent::config_builder()
            // Redirects are followed by hand so the token never leaves
            // huggingface.co.
            .max_redirects(0)
            .http_status_as_error(false)
            .user_agent(format!("webslm/{}", env!("CARGO_PKG_VERSION")))
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .timeout_global(limit)
            .build()
            .into()
    }

    /// The same client, giving up on a request after `limit`: for an answer
    /// that is better to have than to wait for.
    pub(crate) fn within(&self, limit: Duration) -> Self {
        Self {
            agent: Self::agent(Some(limit)),
            ..self.clone()
        }
    }

    /// The public Hub (or `HF_ENDPOINT`), with the token from
    /// [`read_token`].
    pub fn from_env() -> Self {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|e| !e.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ENDPOINT.to_owned());
        Self::new(endpoint, read_token())
    }

    /// The API endpoint.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Whether a token is configured.
    pub fn has_token(&self) -> bool {
        self.token.is_some()
    }

    /// GET `url` following redirects, attaching the token only on
    /// `huggingface.co` hops. Returns the final response and the headers of
    /// the Hub hops.
    fn get(
        &self,
        url: &str,
        range: Option<(u64, Option<u64>)>,
    ) -> Result<(ureq::http::Response<ureq::Body>, FileHeaders)> {
        if crate::offline_mode() {
            return Err(HubError::Offline(url.to_owned()));
        }
        let mut url = url.to_owned();
        let mut headers = FileHeaders::default();
        for _ in 0..=MAX_REDIRECTS {
            let mut request = self.agent.get(&url);
            if let Some(token) = &self.token
                && host_of(&url) == Some(TOKEN_HOST)
            {
                request = request.header("Authorization", token.header());
            }
            match range {
                Some((from, Some(end))) => {
                    request = request.header("Range", format!("bytes={from}-{}", end - 1));
                }
                Some((from, None)) => {
                    request = request.header("Range", format!("bytes={from}-"));
                }
                None => {}
            }
            let response = request.call().map_err(|e| HubError::Network {
                url: url.clone(),
                reason: e.to_string(),
            })?;
            let header = |name: &str| {
                response
                    .headers()
                    .get(name)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned)
            };
            if let Some(etag) = header("x-linked-etag") {
                headers.etag = Some(clean_etag(&etag));
            } else if headers.etag.is_none()
                && let Some(etag) = header("etag")
            {
                headers.etag = Some(clean_etag(&etag));
            }
            if let Some(size) = header("x-linked-size").and_then(|s| s.parse().ok()) {
                headers.size = Some(size);
            }
            let status = response.status().as_u16();
            if (300..400).contains(&status)
                && let Some(location) = header("location")
            {
                url = join_location(&url, &location);
                continue;
            }
            return Ok((response, headers));
        }
        Err(HubError::Network {
            url,
            reason: format!("more than {MAX_REDIRECTS} redirects"),
        })
    }

    /// Turns an error status into a [`HubError`].
    fn status_error(
        &self,
        url: &str,
        repo: &str,
        response: &mut ureq::http::Response<ureq::Body>,
    ) -> HubError {
        let status = response.status().as_u16();
        let code = response
            .headers()
            .get("x-error-code")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let message = response
            .headers()
            .get("x-error-message")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
            .or_else(|| {
                let body = response
                    .body_mut()
                    .with_config()
                    .limit(4096)
                    .read_to_string()
                    .ok()?;
                let json: serde_json::Value = serde_json::from_str(&body).ok()?;
                json.get("error")?.as_str().map(str::to_owned)
            });
        match code.as_deref() {
            Some("GatedRepo") => HubError::Gated {
                repo: repo.to_owned(),
                has_token: self.has_token(),
            },
            Some("RepoNotFound" | "RevisionNotFound") => HubError::RepoNotFound(repo.to_owned()),
            _ if status == 401 && self.token.is_none() => HubError::RepoNotFound(repo.to_owned()),
            _ => HubError::Http {
                url: url.to_owned(),
                status,
                message,
            },
        }
    }

    fn get_json(&self, path: &str, repo: &str) -> Result<serde_json::Value> {
        let url = format!("{}{path}", self.endpoint);
        let (mut response, _) = self.get(&url, None)?;
        if !response.status().is_success() {
            return Err(self.status_error(&url, repo, &mut response));
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(MAX_JSON_BYTES)
            .read_to_vec()
            .map_err(|e| HubError::Network {
                url: url.clone(),
                reason: e.to_string(),
            })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            webslm_core::Error::InvalidFile {
                file: url,
                reason: e.to_string(),
            }
            .into()
        })
    }

    /// Metadata of `repo` at `revision`: the commit sha, file sizes and
    /// hashes, `model_type`, parameter count and gating.
    pub fn model_info(&self, repo: &str, revision: &str) -> Result<ModelInfo> {
        let json = self.get_json(&hub::model_info_path(repo, revision), repo)?;
        Ok(ModelInfo::from_json(&json)?)
    }

    /// Searches models by name, most downloaded first (unfiltered: pass the
    /// result to [`webslm_core::hub::filter_search`]).
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<ModelInfo>> {
        let json = self.get_json(&hub::search_path(query, limit), query)?;
        let bytes = serde_json::to_vec(&json).unwrap_or_default();
        Ok(ModelInfo::list_from_json(&bytes)?)
    }

    /// Downloads a whole small file into memory.
    pub fn read_file(&self, repo: &str, revision: &str, file: &str) -> Result<Vec<u8>> {
        let url = format!(
            "{}{}",
            self.endpoint,
            hub::resolve_path(repo, revision, file)
        );
        let (mut response, _) = self.get(&url, None)?;
        if !response.status().is_success() {
            return Err(self.status_error(&url, repo, &mut response));
        }
        response
            .body_mut()
            .with_config()
            .limit(MAX_JSON_BYTES)
            .read_to_vec()
            .map_err(|e| HubError::Network {
                url,
                reason: e.to_string(),
            })
    }

    /// Reads bytes `start..end` of `file` with a `Range` request (e.g. a
    /// safetensors header, without the weights). A server that ignores the
    /// range and sends the whole file is handled; at most
    /// [`MAX_RANGE_BYTES`] are read.
    pub fn read_range(
        &self,
        repo: &str,
        revision: &str,
        file: &str,
        start: u64,
        end: u64,
    ) -> Result<Vec<u8>> {
        let url = format!(
            "{}{}",
            self.endpoint,
            hub::resolve_path(repo, revision, file)
        );
        if end <= start || end - start > MAX_RANGE_BYTES {
            return Err(HubError::Http {
                url,
                status: 416,
                message: Some(format!("range {start}..{end} is empty or too large")),
            });
        }
        let (mut response, _) = self.get(&url, Some((start, Some(end))))?;
        let status = response.status().as_u16();
        if !response.status().is_success() {
            return Err(self.status_error(&url, repo, &mut response));
        }
        let network = |e: ureq::Error| HubError::Network {
            url: url.clone(),
            reason: e.to_string(),
        };
        let want = (end - start) as usize;
        if status == 206 {
            let bytes = response
                .body_mut()
                .with_config()
                .limit(MAX_RANGE_BYTES)
                .read_to_vec()
                .map_err(network)?;
            return Ok(bytes.into_iter().take(want).collect());
        }
        // The whole file: skip to `start`.
        let mut reader = response.into_body().into_reader();
        std::io::copy(&mut (&mut reader).take(start), &mut std::io::sink()).map_err(|e| {
            HubError::Network {
                url: url.clone(),
                reason: e.to_string(),
            }
        })?;
        let mut bytes = Vec::with_capacity(want);
        reader
            .take(want as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| HubError::Network {
                url: url.clone(),
                reason: e.to_string(),
            })?;
        Ok(bytes)
    }

    /// Downloads `file` of `repo` at commit `sha` into `partial`, resuming
    /// from its current length with a `Range` request. `on_progress` gets
    /// `(bytes on disk, total size)`. Returns the Hub's headers (ETag and
    /// size) for verification.
    pub(crate) fn download_to(
        &self,
        repo: &str,
        sha: &str,
        file: &str,
        partial: &Path,
        expected_size: Option<u64>,
        on_progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<FileHeaders> {
        let url = format!("{}{}", self.endpoint, hub::resolve_path(repo, sha, file));
        let mut have = std::fs::metadata(partial).map_or(0, |m| m.len());
        if expected_size.is_some_and(|size| have > size) {
            have = 0;
        }
        let (mut response, headers) = self.get(&url, (have > 0).then_some((have, None)))?;
        let status = response.status().as_u16();
        let total = expected_size.or(headers.size);
        let append = match status {
            206 => true,
            200 => false,
            // The partial file already holds everything (or more).
            416 if total == Some(have) => {
                on_progress(have, total);
                return Ok(headers);
            }
            _ => return Err(self.status_error(&url, repo, &mut response)),
        };
        let out = if append {
            OpenOptions::new().append(true).open(partial)
        } else {
            have = 0;
            File::create(partial)
        }
        .map_err(|e| io_error(partial, e))?;
        let mut writer = BufWriter::with_capacity(1 << 20, out);
        let mut reader = response.into_body().into_reader();
        let mut buf = vec![0u8; 1 << 16];
        on_progress(have, total);
        loop {
            let n = reader.read(&mut buf).map_err(|e| HubError::Network {
                url: url.clone(),
                reason: e.to_string(),
            })?;
            if n == 0 {
                break;
            }
            writer
                .write_all(&buf[..n])
                .map_err(|e| io_error(partial, e))?;
            have += n as u64;
            on_progress(have, total);
        }
        writer.flush().map_err(|e| io_error(partial, e))?;
        writer
            .into_inner()
            .map_err(|e| io_error(partial, e.into_error()))?
            .sync_all()
            .map_err(|e| io_error(partial, e))?;
        Ok(headers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_hosts() {
        assert_eq!(
            host_of("https://huggingface.co/api/x"),
            Some("huggingface.co")
        );
        assert_eq!(
            host_of("https://huggingface.co:443/x"),
            Some("huggingface.co")
        );
        assert_eq!(
            host_of("https://user@cdn-lfs.huggingface.co/x?y"),
            Some("cdn-lfs.huggingface.co")
        );
        assert_eq!(host_of("http://127.0.0.1:8080"), Some("127.0.0.1"));
        assert_eq!(host_of("no-scheme"), None);
        // Look-alike hosts do not get the token.
        assert_ne!(
            host_of("https://huggingface.co.evil.com/"),
            Some(TOKEN_HOST)
        );
    }

    #[test]
    fn joins_redirect_locations() {
        let base = "https://huggingface.co/org/name/resolve/main/config.json";
        assert_eq!(
            join_location(base, "/api/resolve-cache/x"),
            "https://huggingface.co/api/resolve-cache/x"
        );
        assert_eq!(
            join_location(base, "https://cdn.example/a"),
            "https://cdn.example/a"
        );
        assert_eq!(
            join_location(base, "other.json"),
            "https://huggingface.co/org/name/resolve/main/other.json"
        );
    }

    #[test]
    fn cleans_etags_and_hides_tokens() {
        assert_eq!(clean_etag("W/\"abc\""), "abc");
        assert_eq!(clean_etag("\"5af5\""), "5af5");
        let token = Token::new(" hf_secret\n").unwrap();
        assert_eq!(token.header(), "Bearer hf_secret");
        assert_eq!(format!("{token:?}"), "Token(***)");
        assert!(Token::new("  ").is_none());
    }
}
