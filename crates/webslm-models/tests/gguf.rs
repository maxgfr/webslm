//! GGUF files converted by llama.cpp's own converter against the
//! safetensors checkpoint they come from.
//!
//! `scripts/fixtures/make_gguf_fixtures.py` converts SmolLM2-135M-Instruct
//! to `fixtures/cache/gguf/SmolLM2-135M-Instruct-{f16,q8_0}.gguf` with
//! llama.cpp's `convert_hf_to_gguf.py` at a pinned commit (`--outtype f16`
//! and `--outtype q8_0`); tests whose files are missing are skipped with a
//! message.
//!
//! - Every tensor of the files, under its Hugging Face name (the llama query
//!   and key rows put back in the `transformers` order), equals the
//!   checkpoint's converted by webslm: F16 bits for the F16 file, the same
//!   `Q8_0` blocks for the Q8_0 file (llama.cpp's quantizer and webslm's give
//!   the same blocks, and loading the file keeps them).
//! - So the logits are the same, bit for bit: the F16 file against the
//!   checkpoint loaded in F16, the Q8_0 file against the checkpoint
//!   quantized to Q8_0 at load.
//! - The tokenizer webslm builds from the file's `tokenizer.ggml.*` metadata
//!   encodes like the checkpoint's `tokenizer.json`, and the chat template
//!   of the file renders the same prompts.

use std::path::PathBuf;

use pollster::block_on;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::gguf::GgufSource;
use webslm_core::{ChatMessage, Dtype, LocalDirSource, Tokenizer, WeightFormat, WeightSource};
use webslm_cpu::CpuBackend;
use webslm_models::{ForwardOptions, LanguageModel, LoadOptions, Logits};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn checkpoint_dir() -> PathBuf {
    root().join("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct")
}

/// The converted file, or `None` (with a message) when the fixtures are
/// missing.
fn gguf_file(outtype: &str) -> Option<(PathBuf, String)> {
    let dir = root().join("fixtures/cache/gguf");
    let file = format!("SmolLM2-135M-Instruct-{outtype}.gguf");
    if !dir.join(&file).is_file() || !checkpoint_dir().join("model.safetensors").is_file() {
        eprintln!(
            "skipped: {file} or the SmolLM2 checkpoint is missing (run `uv run scripts/fixtures/make_gguf_fixtures.py`)"
        );
        return None;
    }
    Some((dir, file))
}

fn open_gguf(dir: &PathBuf, file: &str) -> GgufSource<LocalDirSource> {
    block_on(GgufSource::open(LocalDirSource::new(dir), file)).unwrap()
}

/// Prompts covering the chat template, digits, punctuation, unicode and
/// special tokens.
const TEXTS: &[&str] = &[
    "Hello, world! What's the capital of France?",
    "Numbers: 3.14159, 2026-12-01, 1,000,000 and 42nd.",
    "  leading spaces,\ttabs\nand\n\nnewlines   ",
    "Ünïcödé: café, naïve, 東京, Ελληνικά, emoji 🙂👍",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "fn main() { println!(\"{}\", x[0] >= 1 && y != 'z'); }",
];

#[test]
fn tokenizer_and_chat_template_match_the_checkpoint() {
    let Some((dir, file)) = gguf_file("q8_0") else {
        return;
    };
    let source = open_gguf(&dir, &file);
    assert_eq!(
        source.gguf().get_str("tokenizer.ggml.pre"),
        Some("smollm"),
        "pre-tokenizer"
    );
    let ours =
        Tokenizer::from_bytes(&block_on(source.read("tokenizer.json", None)).unwrap()).unwrap();
    let reference =
        Tokenizer::from_bytes(&std::fs::read(checkpoint_dir().join("tokenizer.json")).unwrap())
            .unwrap();
    assert_eq!(ours.vocab_size(), reference.vocab_size());
    for text in TEXTS {
        for special in [false, true] {
            let ids = reference.encode(text, special).unwrap();
            assert_eq!(ours.encode(text, special).unwrap(), ids, "{text:?}");
            assert_eq!(
                ours.decode(&ids, false).unwrap(),
                reference.decode(&ids, false).unwrap()
            );
        }
    }

    // The same rendered prompt and stop tokens through the whole loader.
    let messages = [
        ChatMessage::system("You are concise."),
        ChatMessage::user("What is 2 + 2?"),
    ];
    let options = LoadOptions {
        weight_format: WeightFormat::Q8_0,
        context_length: Some(64),
        ..LoadOptions::default()
    };
    let gguf = block_on(LanguageModel::load(source, CpuBackend, &options)).unwrap();
    let kwargs = serde_json::Map::new();
    let prompt = gguf.render_chat(&messages, &kwargs).unwrap();
    let stops = gguf.stop_tokens.clone();
    drop(gguf);
    let reference = block_on(LanguageModel::load(
        LocalDirSource::new(checkpoint_dir()),
        CpuBackend,
        &options,
    ))
    .unwrap();
    assert_eq!(prompt, reference.render_chat(&messages, &kwargs).unwrap());
    assert!(
        stops.iter().all(|id| reference.stop_tokens.contains(id)),
        "{stops:?} vs {:?}",
        reference.stop_tokens
    );
}

/// Every tensor of the GGUF file, read in `format`, equals the checkpoint's
/// read in `format` (norms compared as f32).
fn same_tensors(outtype: &str, format: WeightFormat) {
    let Some((dir, file)) = gguf_file(outtype) else {
        return;
    };
    let gguf = block_on(Checkpoint::open(open_gguf(&dir, &file))).unwrap();
    let reference = block_on(Checkpoint::open(LocalDirSource::new(checkpoint_dir()))).unwrap();
    let mut names: Vec<&str> = reference.tensor_names().collect();
    names.sort_unstable();
    // Tied: llama.cpp writes no output matrix, and neither checkpoint has
    // an `lm_head.weight`.
    let mut gguf_names: Vec<&str> = gguf.tensor_names().collect();
    gguf_names.sort_unstable();
    assert_eq!(gguf_names, names);
    for name in names {
        let ours = gguf.require(name).unwrap();
        let theirs = reference.require(name).unwrap();
        assert_eq!(ours.shape, theirs.shape, "{name}");
        if ours.shape.len() == 2 {
            let expected = match outtype {
                "f16" => Dtype::F16,
                _ => Dtype::Q8_0,
            };
            assert_eq!(ours.dtype, expected, "{name}");
            let a = block_on(gguf.read_weight(name, format)).unwrap();
            let b = block_on(reference.read_weight(name, format)).unwrap();
            assert!(a == b, "{name}: the {format} weights differ");
        } else {
            assert_eq!(ours.dtype, Dtype::F32, "{name}");
            assert_eq!(
                block_on(gguf.read_f32(name)).unwrap(),
                block_on(reference.read_f32(name)).unwrap(),
                "{name}"
            );
        }
    }
}

#[test]
fn f16_file_holds_the_checkpoint_in_f16() {
    same_tensors("f16", WeightFormat::F16);
}

#[test]
fn q8_0_file_holds_webslm_q8_0_blocks() {
    same_tensors("q8_0", WeightFormat::Q8_0);
}

/// Logits of every position of `ids`, loaded from `source`.
fn logits<S: WeightSource>(source: S, format: WeightFormat, ids: &[u32]) -> Vec<f32> {
    let options = LoadOptions {
        weight_format: format,
        context_length: Some(256),
        ..LoadOptions::default()
    };
    let lm = block_on(LanguageModel::load(source, CpuBackend, &options)).unwrap();
    let mut state = lm.model.new_state().unwrap();
    let forward = ForwardOptions {
        logits: Logits::All,
        hidden_states: Vec::new(),
    };
    block_on(lm.model.forward_with(&mut state, ids, 0, &forward))
        .unwrap()
        .logits
        .unwrap()
}

fn same_logits(outtype: &str, format: WeightFormat) {
    let Some((dir, file)) = gguf_file(outtype) else {
        return;
    };
    let reference =
        Tokenizer::from_bytes(&std::fs::read(checkpoint_dir().join("tokenizer.json")).unwrap())
            .unwrap();
    let ids = reference.encode(&TEXTS.concat(), false).unwrap();
    // One model at a time.
    let ours = logits(open_gguf(&dir, &file), format, &ids);
    let theirs = logits(LocalDirSource::new(checkpoint_dir()), format, &ids);
    assert_eq!(ours.len(), ids.len() * 49152);
    let max = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "{outtype}: {} positions, largest logit difference {max}",
        ids.len()
    );
    assert!(
        ours.iter()
            .zip(&theirs)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{outtype}: logits differ by up to {max}"
    );
}

#[test]
fn f16_file_gives_the_logits_of_the_checkpoint_in_f16() {
    same_logits("f16", WeightFormat::F16);
}

#[test]
fn q8_0_file_gives_the_logits_of_the_checkpoint_in_q8_0() {
    same_logits("q8_0", WeightFormat::Q8_0);
}
