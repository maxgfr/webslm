//! The `webslm` binary; everything lives in the library (`src/lib.rs`).

use std::process::ExitCode;

fn main() -> ExitCode {
    webslm_cli::main()
}
