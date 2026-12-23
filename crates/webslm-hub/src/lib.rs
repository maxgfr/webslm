//! Native Hugging Face Hub client and local model cache.
//!
//! - [`HubClient`]: resolves `repo[@revision]` to a commit, searches models,
//!   and downloads files with HTTP `Range` resume and integrity checks (size,
//!   then the LFS SHA-256 or the git blob SHA-1 the Hub reports). The token
//!   (`HF_TOKEN`, or the file `hf auth login` writes) is only ever sent to
//!   `huggingface.co`, never to the CDN a download redirects to.
//! - [`Cache`]: the on-disk layout, `<root>/<org>/<name>/<sha>/<file>` plus
//!   `<root>/<org>/<name>/refs/<revision>` files holding the commit a branch
//!   or tag resolved to, so a model pulled once loads with the network off.
//! - [`pull`]: downloads exactly the files a model needs (configs,
//!   tokenizer, chat template, safetensors weights) into the cache.
//! - [`QuantizedWeights`]: converted (quantized) weights cached next to a
//!   snapshot, so that loading a model again skips the conversion.
//!
//! Request paths, search filtering and file selection come from
//! [`webslm_core::hub`], shared with the browser build. TLS is pure Rust
//! (rustls with bundled web PKI roots): no OpenSSL.

mod cache;
mod client;
mod media;
mod pull;
pub mod quantized;

pub use cache::{
    Cache, CachedModel, CachedSnapshot, MANIFEST_FILE, Manifest, Snapshot, default_root,
};
pub use client::{DEFAULT_ENDPOINT, HubClient, MAX_RANGE_BYTES, Token, read_token};
pub use media::{fetch_public_url, is_public_address};
pub use pull::{CachedChoice, PullEvent, find_cached, pull, pull_file, resolve_offline};
pub use quantized::{QUANTIZED_FILE, QuantizedOutcome, QuantizedWeights};

/// Convenience alias for results produced by `webslm-hub`.
pub type Result<T, E = HubError> = std::result::Result<T, E>;

/// Errors raised while talking to the Hub or managing the cache.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HubError {
    /// The request never got an HTTP response (DNS, TLS, connection...).
    #[error("cannot reach {url}: {reason}")]
    Network { url: String, reason: String },

    /// The Hub answered with an error status.
    #[error("{url} returned HTTP {status}{}", message.as_deref().map(|m| format!(": {m}")).unwrap_or_default())]
    Http {
        url: String,
        status: u16,
        message: Option<String>,
    },

    /// The repository or revision does not exist (or is private).
    #[error(
        "{0} not found on Hugging Face (check the name, or set HF_TOKEN for a private repository)"
    )]
    RepoNotFound(String),

    /// The repository is gated and the token is missing or not granted.
    #[error(
        "{repo} is gated: accept its terms on https://huggingface.co/{repo} and set HF_TOKEN (or run `hf auth login`){}",
        if *has_token { "; the current token has not been granted access" } else { "" }
    )]
    Gated { repo: String, has_token: bool },

    /// A downloaded file does not match what the Hub announced.
    #[error("integrity check failed for {file}: {reason}")]
    Integrity { file: String, reason: String },

    /// A local file operation failed.
    #[error("{path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// Offline mode is on: no request is made.
    #[error("offline mode is on (WEBSLM_OFFLINE / HF_HUB_OFFLINE): cannot reach {0}")]
    Offline(String),

    /// Offline mode is on and the model is not in the cache.
    #[error("{0} is not in the cache and offline mode is on (HF_HUB_OFFLINE / WEBSLM_OFFLINE)")]
    NotCached(String),

    /// Invalid input or Hub metadata.
    #[error(transparent)]
    Core(#[from] webslm_core::Error),
}

impl HubError {
    /// Whether retrying with the network might succeed (the cache can be
    /// used instead).
    pub fn is_network(&self) -> bool {
        matches!(self, Self::Network { .. })
            || matches!(self, Self::Http { status, .. } if *status >= 500 || *status == 429)
    }
}

pub(crate) fn io_error(path: &std::path::Path, source: std::io::Error) -> HubError {
    HubError::Io {
        path: path.display().to_string(),
        source,
    }
}

/// Whether offline mode is on: `WEBSLM_OFFLINE` or `HF_HUB_OFFLINE` set to
/// `1`, `true`, `yes` or `on`.
pub fn offline_mode() -> bool {
    ["WEBSLM_OFFLINE", "HF_HUB_OFFLINE"].iter().any(|var| {
        std::env::var(var).is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    })
}
