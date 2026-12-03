//! The `webslm` command-line tool.
//!
//! ```text
//! webslm search <query>            find compatible models on Hugging Face
//! webslm pull <repo>[@revision]    download a model into the cache
//! webslm ls | rm <repo> | info <repo>
//! webslm run <repo> "prompt"       one answer, streamed to stdout
//! webslm image <repo> "prompt"     text-to-image, written as PNG
//! webslm chat <repo>               interactive conversation
//! webslm serve <repo>...           OpenAI-compatible HTTP server
//! webslm bench <repo>              prefill and decode speed, as JSON
//! webslm fit <repo>                memory per format, CPU and GPU fit, decode speed
//! webslm embed <repo> "text"...    embeddings of texts with an encoder, as JSON
//! webslm transcribe <repo> <file>  speech to text with a Whisper model
//! webslm train <repo> --data f.jsonl  LoRA or dense training, PEFT adapter out
//! ```
//!
//! A `<repo>` is a Hugging Face repository (`org/name`, optionally
//! `@revision`) or a local checkpoint directory. Models are pulled on first
//! use and loaded from the cache afterwards, without network access.
//!
//! Models run on the GPU (Metal, Vulkan, DX12) or the CPU backend
//! (`--device auto|gpu|cpu`, see [`model::Device`]). The CPU backend is
//! multithreaded across the available cores, capped by the cgroup CPU
//! quota in a container ([`threads`]; `--threads` or `WEBSLM_THREADS` to
//! override). Converted weights of Hub models are cached next to their
//! snapshot ([`webslm_hub::QuantizedWeights`]), so a restart does not
//! quantize again.

use std::process::ExitCode;

pub mod args;
pub mod bench;
pub mod commands;
pub mod embed;
pub mod export;
pub mod fit;
pub mod generate;
pub mod image;
pub mod media;
pub mod model;
pub mod serve;
pub mod train;
pub mod transcribe;

/// The CPU thread count (shared with the Node addon).
pub use webslm_native::{threads, with_engine};

/// Errors surfaced to the user (printed as `error: ...`).
pub type CliError = Box<dyn std::error::Error + Send + Sync>;

/// Result of a command.
pub type CliResult<T = ()> = Result<T, CliError>;

/// Sizes the CPU thread pool: `threads` when given, else the available
/// cores capped by the cgroup CPU quota (see [`threads`]). Returns the
/// choice made.
pub fn configure_threads(threads: Option<usize>) -> CliResult<threads::ThreadChoice> {
    let choice = threads::choose(threads);
    webslm_cpu::set_num_threads(choice.threads)?;
    Ok(choice)
}

/// Entry point of the binary.
pub fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    let parsed = args::parse(args::legacy_to_run(argv));
    match commands::dispatch(parsed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
