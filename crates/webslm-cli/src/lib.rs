//! The `webslm` command-line tool.
//!
//! ```text
//! webslm search <query>            find compatible models on Hugging Face
//! webslm pull <repo>[@revision]    download a model into the cache
//! webslm ls | rm <repo> | info <repo>
//! webslm run <repo> "prompt"       one answer, streamed to stdout
//! webslm chat <repo>               interactive conversation
//! webslm serve <repo>...           OpenAI-compatible HTTP server
//! ```
//!
//! A `<repo>` is a Hugging Face repository (`org/name`, optionally
//! `@revision`) or a local checkpoint directory. Models are pulled on first
//! use and loaded from the cache afterwards, without network access.
//!
//! Models run on the CPU backend, multithreaded across
//! [`std::thread::available_parallelism`] threads (`--threads` or
//! `WEBSLM_THREADS` to override).

use std::process::ExitCode;

pub mod args;
pub mod commands;
pub mod generate;
pub mod model;
pub mod serve;

/// Errors surfaced to the user (printed as `error: ...`).
pub type CliError = Box<dyn std::error::Error + Send + Sync>;

/// Result of a command.
pub type CliResult<T = ()> = Result<T, CliError>;

/// Sizes the CPU thread pool: `threads` when given, else every available
/// core (the cgroup CPU quota on Linux). Returns the thread count in use.
pub fn configure_threads(threads: Option<usize>) -> CliResult<usize> {
    let n = match threads {
        Some(n) => n,
        None => std::thread::available_parallelism().map_or(1, usize::from),
    };
    webslm_cpu::set_num_threads(n)?;
    Ok(n)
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
