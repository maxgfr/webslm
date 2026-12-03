//! Running webslm natively: what the command-line tool (`webslm-cli`) and
//! the Node addon (`webslm-node`) share.
//!
//! - [`load`]: loading a checkpoint (a directory, or a GGUF file:
//!   [`source`]) on the device asked for
//!   (`auto | gpu | cpu`: Metal, Vulkan or DX12 through `wgpu`, or the
//!   CPU backend), in the weight format asked for (`auto`: Q8_0 unless it
//!   does not fit), with a LoRA adapter, the converted-weight cache of Hub
//!   snapshots, and the fallback to the CPU when the GPU fails under
//!   `auto`; encoders (embedding models) through [`load_encoder`], speech
//!   recognition models through [`load_speech`];
//! - [`fit`]: the memory of the machine (measured with maxgfr/sift's
//!   `sift-core`) and of the GPU against the estimate of a model, and the
//!   `auto` choices made from them;
//! - [`image`]: loading a text-to-image pipeline on the device asked for;
//! - [`threads`]: the CPU thread count, capped by the cgroup CPU quota in
//!   a container;
//! - [`prefix`]: the prefix KV cache on disk, and the fingerprint of a
//!   loaded model.
//!
//! Not built for wasm32.

pub mod fit;
pub mod image;
pub mod load;
pub mod prefix;
pub mod source;
pub mod threads;

pub use load::{
    AdapterSpec, Device, EncoderEngine, Engine, LoadError, LoadRequest, Loaded, LoadedEncoder,
    LoadedSpeech, Quant, QuantizedRoot, SpeechEngine, is_encoder, is_speech, load, load_encoder,
    load_speech,
};

/// Sizes the CPU thread pool: `threads` when given, else the available
/// cores capped by the cgroup CPU quota (see [`threads`]). Returns the
/// choice made. The pool is process-wide and sized once: later calls with
/// another count fail.
pub fn configure_threads(threads: Option<usize>) -> Result<threads::ThreadChoice, String> {
    let choice = threads::choose(threads);
    webslm_cpu::set_num_threads(choice.threads).map_err(|e| e.to_string())?;
    Ok(choice)
}
