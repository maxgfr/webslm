//! Poucet on webslm against neoteny's own engine.
//!
//! The model is `maxgfr/poucet-demo` at commit
//! `fbc1c5b4663844970923a83eccb2e2b7b69a8181` in
//! `fixtures/cache/maxgfr__poucet-demo/` (`poucet-30-demo.q8_0.gguf`,
//! `model.safetensors`, `tokenizer.json`, `config.json`; see the crate's
//! README); tests are skipped when it is missing.
//!
//! `tests/fixtures/poucet_reference.json` holds what neoteny's engine
//! (`crates/poucet-engine` of maxgfr/neoteny at commit
//! `d48809b7694312d5d08d2b95c4ab88d9cc69c611`, f32 compute on the file's
//! weights dequantized) computes for one text: its token ids, the argmax of
//! every position, the logits of the last one, the reader hidden state and
//! the port's `ρ`, address and query at three positions.

use std::path::PathBuf;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::gguf::GgufSource;
use webslm_core::{LocalDirSource, RecordingSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_example_custom_architecture::{Poucet, register};
use webslm_models::{Activations, ForwardOptions, LanguageModel, LoadOptions, Logits};

const FILE: &str = "poucet-30-demo.q8_0.gguf";

#[derive(Deserialize)]
struct Reference {
    text: String,
    input_ids: Vec<u32>,
    position_argmax: Vec<u32>,
    last_logits: Vec<f32>,
    reader_hidden_last: Vec<f32>,
    positions: Vec<usize>,
    rho: Vec<Vec<f32>>,
    address: Vec<Vec<f32>>,
    query: Vec<Vec<f32>>,
}

fn reference() -> Reference {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/poucet_reference.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn model_dir() -> Option<PathBuf> {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cache/maxgfr__poucet-demo");
    let complete = [FILE, "tokenizer.json", "model.safetensors", "config.json"]
        .iter()
        .all(|f| dir.join(f).is_file());
    if !complete {
        eprintln!(
            "skipped: {} is incomplete (see the crate's README)",
            dir.display()
        );
        return None;
    }
    Some(dir)
}

fn options(format: WeightFormat) -> LoadOptions {
    LoadOptions {
        weight_format: format,
        activations: Activations::F32,
        context_length: Some(256),
        ..LoadOptions::default()
    }
}

/// Largest absolute difference.
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[test]
fn matches_neoteny_engine() {
    let Some(dir) = model_dir() else {
        return;
    };
    let reference = reference();
    let poucet = block_on(Poucet::load(
        LocalDirSource::new(&dir),
        FILE,
        CpuBackend,
        &options(WeightFormat::Q8_0),
    ))
    .unwrap();
    // The Q8_0 blocks are kept: no requantization.
    assert_eq!(poucet.model.model.weight_format(), WeightFormat::Q8_0);
    let ids = poucet
        .model
        .tokenizer
        .encode(&reference.text, false)
        .unwrap();
    assert_eq!(ids, reference.input_ids, "token ids");

    let mut state = poucet.new_state().unwrap();
    let out = block_on(poucet.forward(&mut state, &ids)).unwrap();
    let vocab = poucet.model.model.vocab_size();
    let argmax: Vec<u32> = out
        .logits
        .chunks_exact(vocab)
        .map(webslm_core::sampling::argmax)
        .collect();
    assert_eq!(
        argmax, reference.position_argmax,
        "argmax of every position"
    );
    let n = ids.len();
    let last = &out.logits[(n - 1) * vocab..];
    let d = reference.reader_hidden_last.len();
    let hidden_last = &out.hidden[(n - 1) * d..];
    let logit_diff = max_diff(last, &reference.last_logits);
    let hidden_diff = max_diff(hidden_last, &reference.reader_hidden_last);
    let a = reference.address[0].len();
    let mut port_diff = 0f32;
    for (i, &p) in reference.positions.iter().enumerate() {
        port_diff = port_diff
            .max(max_diff(
                &out.port.rho[p * d..(p + 1) * d],
                &reference.rho[i],
            ))
            .max(max_diff(
                &out.port.address[p * a..(p + 1) * a],
                &reference.address[i],
            ))
            .max(max_diff(
                &out.port.query[p * a..(p + 1) * a],
                &reference.query[i],
            ));
    }
    eprintln!(
        "{n} positions: last logits within {logit_diff:.2e}, reader hidden state within {hidden_diff:.2e}, port (rho, address, query) within {port_diff:.2e}"
    );
    // Both compute in f32 on the same Q8_0 values, summing in other orders.
    assert!(logit_diff < 1e-3, "logits differ by {logit_diff}");
    assert!(hidden_diff < 1e-3, "hidden state differs by {hidden_diff}");
    assert!(port_diff < 1e-4, "port outputs differ by {port_diff}");

    // A second run, position by position, reuses the state and the ρ history.
    let mut stepwise = poucet.new_state().unwrap();
    let mut address = Vec::new();
    for &id in &ids {
        address.extend(
            block_on(poucet.forward(&mut stepwise, &[id]))
                .unwrap()
                .port
                .address,
        );
    }
    let step_diff = max_diff(&address, &out.port.address);
    assert!(step_diff < 1e-4, "stepwise addresses differ by {step_diff}");
}

/// The Q8_0 file holds the blocks webslm makes from the f32 export of the
/// same model (`model.safetensors`, a plain llama checkpoint), so both load
/// as the same Q8_0 model, from a quarter of the bytes.
#[test]
fn q8_0_file_is_the_f32_export_quantized() {
    let Some(dir) = model_dir() else {
        return;
    };
    register();
    let gguf = block_on(GgufSource::open(LocalDirSource::new(&dir), FILE)).unwrap();
    let file = block_on(Checkpoint::open(&gguf)).unwrap();
    let export = block_on(Checkpoint::open(LocalDirSource::new(&dir))).unwrap();
    let hf = |name: &str| -> Option<String> {
        if name == "tok_emb.weight" {
            return Some("model.embed_tokens.weight".to_owned());
        }
        if name == "out_norm.weight" {
            return Some("model.norm.weight".to_owned());
        }
        let rest = name.strip_prefix("blk.")?;
        let (layer, module) = rest.split_once('.')?;
        let module = match module {
            "attn_norm.weight" => "input_layernorm.weight",
            "mlp_norm.weight" => "post_attention_layernorm.weight",
            "attn.q.weight" => "self_attn.q_proj.weight",
            "attn.k.weight" => "self_attn.k_proj.weight",
            "attn.v.weight" => "self_attn.v_proj.weight",
            "attn.o.weight" => "self_attn.o_proj.weight",
            "mlp.gate.weight" => "mlp.gate_proj.weight",
            "mlp.up.weight" => "mlp.up_proj.weight",
            "mlp.down.weight" => "mlp.down_proj.weight",
            _ => return None,
        };
        Some(format!("model.layers.{layer}.{module}"))
    };
    let (mut matrices, mut identical) = (0, 0);
    for name in file.tensor_names() {
        let Some(hf_name) = hf(name) else {
            assert!(name.starts_with("port."), "{name}");
            continue;
        };
        if file.require(name).unwrap().shape.len() != 2 {
            continue;
        }
        matrices += 1;
        let ours = block_on(file.read_weight(name, WeightFormat::Q8_0)).unwrap();
        let theirs = block_on(export.read_weight(&hf_name, WeightFormat::Q8_0)).unwrap();
        identical += usize::from(ours == theirs);
    }
    eprintln!("{identical} of {matrices} matrices: the same Q8_0 blocks");
    assert_eq!(identical, matrices);

    // So the same logits, bit for bit, from the GGUF file and from the f32
    // export quantized at load.
    let ids: Vec<u32> = (0..40).map(|i| (i * 97 + 5) % 8192).collect();
    let logits = |lm: LanguageModel<CpuBackend>| {
        let mut state = lm.model.new_state().unwrap();
        let forward = ForwardOptions {
            logits: Logits::All,
            hidden_states: Vec::new(),
        };
        block_on(lm.model.forward_with(&mut state, &ids, 0, &forward))
            .unwrap()
            .logits
            .unwrap()
    };
    let source = RecordingSource::new(LocalDirSource::new(&dir));
    let gguf = block_on(GgufSource::open(&source, FILE)).unwrap();
    let from_gguf = logits(
        block_on(LanguageModel::load(
            &gguf,
            CpuBackend,
            &options(WeightFormat::Q8_0),
        ))
        .unwrap(),
    );
    let gguf_bytes: u64 = source.records().iter().map(|r| r.bytes_read).sum();
    drop(gguf);
    let source = RecordingSource::new(LocalDirSource::new(&dir));
    let from_export = logits(
        block_on(LanguageModel::load(
            &source,
            CpuBackend,
            &options(WeightFormat::Q8_0),
        ))
        .unwrap(),
    );
    let export_bytes: u64 = source.records().iter().map(|r| r.bytes_read).sum();
    assert!(
        from_gguf
            .iter()
            .zip(&from_export)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    eprintln!(
        "bytes read: {gguf_bytes} from the Q8_0 GGUF file, {export_bytes} from the f32 export"
    );
    assert!(
        gguf_bytes * 3 < export_bytes,
        "{gguf_bytes} vs {export_bytes}"
    );
}
