//! Decision heads exercise the same public model/weight-source APIs as
//! embedding models, with an offline synthetic GGUF and real checkpoints
//! when present. The causal fallback is compared to explicit scoring.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::gguf::{GgmlType, GgufSource, GgufValue, GgufWriter};
use webslm_core::{FilesSource, LocalDirSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::decision::{
    DecisionMode, DecisionOptions, DecisionRequest, DecisionResult, QuestionType, Temperatures,
    decide_lm, readout,
};
use webslm_models::{EncoderModel, LanguageModel, LoadOptions, Session};
use webslm_ops::Backend;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn options() -> LoadOptions {
    LoadOptions {
        weight_format: WeightFormat::F32,
        ..LoadOptions::default()
    }
}

fn synthetic(blocks: u32) -> FilesSource {
    const D: usize = 4;
    let mut w = GgufWriter::new();
    let s = |s: &str| GgufValue::String(s.into());
    w.metadata("general.architecture", s("modern-bert"))
        .metadata("tokenizer.ggml.model", s("gpt2"))
        .metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                [
                    "[CLS]", "[SEP]", "[MASK]", "q", "s", "a", "b", "c", "f", "l", "e", "t", "r",
                    "u",
                ]
                .map(s)
                .to_vec(),
            ),
        )
        .metadata(
            "tokenizer.ggml.token_type",
            GgufValue::Array(
                (0..14)
                    .map(|i| GgufValue::I32(if i < 3 { 3 } else { 1 }))
                    .collect(),
            ),
        )
        .metadata("tokenizer.ggml.merges", GgufValue::Array(vec![]))
        .metadata("tokenizer.ggml.seperator_token_id", GgufValue::U32(1))
        .metadata("tokenizer.ggml.mask_token_id", GgufValue::U32(2))
        .metadata(
            "tokenizer.chat_template.systemone",
            s("[CLS]q[SEP]{% for o in options %}[MASK]{{o.key}}{% endfor %}[SEP]s[SEP]"),
        )
        .metadata("modern-bert.decision.type", s("laya"))
        .metadata(
            "modern-bert.decision.temperature.choice.3_4",
            GgufValue::F32(2.0),
        );
    for (key, value) in [
        ("block_count", blocks + 1),
        ("embedding_length", D as u32),
        ("attention.head_count", 1),
        ("feed_forward_length", D as u32),
        ("context_length", 64),
        ("decision.block_count", blocks),
        ("decision.max_head_tokens", 32),
    ] {
        w.metadata(format!("modern-bert.{key}"), GgufValue::U32(value));
    }
    fn weight(w: &mut GgufWriter, name: &str, shape: &[usize], values: Vec<f32>) {
        w.tensor(
            name,
            shape,
            GgmlType::F32,
            values.into_iter().flat_map(f32::to_le_bytes).collect(),
        );
    }
    fn ones(w: &mut GgufWriter, name: &str) {
        weight(w, name, &[D], vec![1.0; D]);
    }
    fn zeros(w: &mut GgufWriter, name: &str, shape: &[usize]) {
        weight(w, name, shape, vec![0.0; shape.iter().product()]);
    }
    weight(
        &mut w,
        "token_embd.weight",
        &[14, D],
        (0..14 * D).map(|i| (i % 7) as f32 / 8.0).collect(),
    );
    ones(&mut w, "token_embd_norm.weight");
    ones(&mut w, "output_norm.weight");
    zeros(&mut w, "token_types.weight", &[3, D]);
    for layer in 0..=blocks {
        for (name, shape) in [
            ("attn_qkv", [3 * D, D]),
            ("attn_output", [D, D]),
            ("ffn_up", [if layer == 0 { 2 * D } else { D }, D]),
            ("ffn_down", [D, D]),
        ] {
            zeros(&mut w, &format!("blk.{layer}.{name}.weight"), &shape);
        }
        ones(&mut w, &format!("blk.{layer}.attn_norm.weight"));
        ones(&mut w, &format!("blk.{layer}.ffn_norm.weight"));
    }
    ones(&mut w, "cls.norm.weight");
    zeros(&mut w, "cls.weight", &[D, D]);
    zeros(&mut w, "cls.output.weight", &[D]);
    FilesSource::from_iter([("model.gguf", w.to_bytes())])
}

fn request() -> DecisionRequest {
    serde_json::from_str(r#"{"state":"s","questions":[{"type":"choice","question":"q","options":["a","b","c"]},{"type":"noul","question":"q"},{"type":"score","question":"q","options":["a","b","c"]}]}"#).unwrap()
}

fn check_synthetic<B: Backend + Clone>(backend: B) {
    block_on(async {
        for blocks in [1, 3] {
            let source = GgufSource::open(synthetic(blocks), "model.gguf")
                .await
                .unwrap();
            let model = EncoderModel::load(source, backend.clone(), &options())
                .await
                .unwrap();
            let info = model.decision_info().unwrap();
            assert_eq!(info.kind, "head");
            assert_eq!(info.temperatures["choice.3_4"], 2.0);
            let req = request();
            let out = model
                .decide(&req, &DecisionOptions::default())
                .await
                .unwrap();
            assert_eq!(out.len(), 3);
            assert_eq!(out[0].choice, Some(0));
            assert_eq!(out[0].confidence, Some(0.0));
            assert_eq!(out[0].probs, vec![1.0 / 3.0; 3]);
            assert!(out[0].calibrated);
            assert_eq!(out[1].p_true, Some(0.5));
            assert!(!out[1].calibrated);
            assert_eq!(out[2].expected, Some(1.0));
            let mut invalid = req.clone();
            invalid.questions[0].options.clear();
            assert!(
                model
                    .decide(&invalid, &DecisionOptions::default())
                    .await
                    .is_err()
            );
        }
    });
}

#[test]
fn metadata_selects_a_variable_head() {
    check_synthetic(CpuBackend);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn synthetic_head_on_gpu() {
    if let Ok(gpu) = block_on(webslm_gpu::GpuBackend::new()) {
        check_synthetic(gpu);
    } else {
        eprintln!("skipping: no GPU adapter");
    }
}

#[derive(Deserialize)]
struct Golden {
    #[serde(flatten)]
    request: DecisionRequest,
    probabilities: Vec<Vec<f32>>,
}

fn compare(key: &str, golden: &Golden, actual: &[DecisionResult], tolerance: f32) {
    assert_eq!(actual.len(), golden.probabilities.len());
    for (i, (result, reference)) in actual.iter().zip(&golden.probabilities).enumerate() {
        assert_eq!(result.probs.len(), reference.len());
        assert!((result.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let diff = result
            .probs
            .iter()
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        eprintln!("{key}: question {i}: max probability difference {diff:e}");
        assert!(
            diff < tolerance,
            "question {i}: {:?} != {:?}",
            result.probs,
            reference
        );
        let n = reference.len() as f32;
        match result.kind {
            QuestionType::Choice => {
                let best = (1..reference.len()).fold(0, |best, i| {
                    if reference[i] > reference[best] {
                        i
                    } else {
                        best
                    }
                });
                assert_eq!(result.choice, Some(best));
                let confidence = ((reference[best] - 1.0 / n) / (1.0 - 1.0 / n)).max(0.0);
                assert!((result.confidence.unwrap() - confidence).abs() < tolerance * 2.0);
            }
            QuestionType::Score => {
                let expected = reference
                    .iter()
                    .enumerate()
                    .map(|(i, p)| i as f32 * p)
                    .sum::<f32>();
                assert!((result.expected.unwrap() - expected).abs() < tolerance * n * n);
            }
            QuestionType::Noul => {
                assert!((result.p_true.unwrap() - reference[1]).abs() < tolerance)
            }
        }
    }
}

fn matches_pytorch<B: Backend>(key: &str, repo: &str, backend: B) {
    let dir = root().join("cache").join(repo.replace('/', "__"));
    let golden_file = root().join(format!("golden/decision_{key}.json"));
    if !dir.join("model.safetensors").exists() || !golden_file.exists() {
        eprintln!("skipping: {key} checkpoint or reference not available");
        return;
    }
    let golden: Golden = serde_json::from_slice(&std::fs::read(golden_file).unwrap()).unwrap();
    block_on(async {
        let model = EncoderModel::load(LocalDirSource::new(dir), backend, &options())
            .await
            .unwrap();
        let actual = model
            .decide(&golden.request, &DecisionOptions::default())
            .await
            .unwrap();
        compare(key, &golden, &actual, 1e-4);
    });
}

#[test]
fn oscar_matches_pytorch() {
    matches_pytorch("oscar", "mgoeckel/oscar-1-17m", CpuBackend);
}

#[test]
fn laya_matches_pytorch() {
    matches_pytorch("laya", "convaiinnovations/laya", CpuBackend);
}

#[test]
fn julia_matches_pytorch() {
    matches_pytorch("julia", "SupersonicLabs/Julia-1", CpuBackend);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn oscar_matches_pytorch_on_gpu() {
    if let Ok(gpu) = block_on(webslm_gpu::GpuBackend::new()) {
        matches_pytorch("oscar", "mgoeckel/oscar-1-17m", gpu);
    } else {
        eprintln!("skipping: no GPU adapter");
    }
}

#[test]
fn lm_fallback_matches_explicit_scoring() {
    let dir = root().join("cache/HuggingFaceTB__SmolLM2-135M-Instruct");
    if !dir.join("model.safetensors").exists() {
        eprintln!("skipping: SmolLM2 is not downloaded");
        return;
    }
    block_on(async {
        let mut opt = options();
        opt.context_length = Some(128);
        let model = Rc::new(
            LanguageModel::load(LocalDirSource::new(dir), CpuBackend, &opt)
                .await
                .unwrap(),
        );
        let request: DecisionRequest = serde_json::from_str(r#"{"state":"A cat purrs.","questions":[{"type":"choice","question":"Which animal?","options":["cat","dog"]}]}"#).unwrap();
        let out = decide_lm(
            model.clone(),
            &request,
            &DecisionOptions {
                mode: DecisionMode::LmScoring,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let prompt = model.render_chat(&[webslm_core::chat::ChatMessage::user("State: A cat purrs.\nchoice question: Which animal?\nOptions: [\"cat\",\"dog\"]\nAnswer with one option.")], &Default::default()).unwrap();
        let prefix = model.tokenizer.encode(&prompt, false).unwrap();
        let options = [" cat", " dog"].map(|s| model.tokenizer.encode(s, false).unwrap());
        let scores = Session::new(model)
            .unwrap()
            .score_continuations(&prefix, &options)
            .await
            .unwrap();
        let sums = scores
            .iter()
            .map(|v| v.iter().map(|s| f64::from(*s)).sum::<f64>())
            .collect::<Vec<_>>();
        let expected = readout(QuestionType::Choice, &sums, &Temperatures::new()).unwrap();
        assert_eq!(out[0].probs, expected.probs);
        assert!(!out[0].calibrated);
    });
}

fn matches_gguf_reference(key: &str, repo: &str, file: &str, tolerance: f32) {
    let dir = root().join("cache").join(repo.replace('/', "__"));
    if !dir.join(file).exists() {
        eprintln!("skipping: {file} not downloaded");
        return;
    }
    let golden: Golden = serde_json::from_slice(
        &std::fs::read(root().join(format!("golden/decision_{key}.json"))).unwrap(),
    )
    .unwrap();
    block_on(async {
        let source = GgufSource::open(LocalDirSource::new(dir), file)
            .await
            .unwrap();
        let model = EncoderModel::load(source, CpuBackend, &options())
            .await
            .unwrap();
        let actual = model
            .decide(&golden.request, &DecisionOptions::default())
            .await
            .unwrap();
        compare(key, &golden, &actual, tolerance);
    });
}

#[test]
fn laya_gguf_matches_llama_cpp() {
    matches_gguf_reference("laya_gguf", "ggml-org/Laya-GGUF", "Laya-BF16.gguf", 1e-4);
}

#[test]
fn julia_gguf_matches_llama_cpp() {
    matches_gguf_reference(
        "julia_gguf",
        "ggml-org/Julia-1-GGUF",
        "Julia-1-BF16.gguf",
        1e-4,
    );
}

#[test]
fn laya_q8_gguf_matches_llama_cpp() {
    // Different quantized activation/reduction kernels: compare the Q8
    // file separately from the F32 parity case (measured <= 1.3e-3).
    matches_gguf_reference(
        "laya_gguf_q8",
        "ggml-org/Laya-GGUF",
        "Laya-Q8_0.gguf",
        0.002,
    );
}
#[test]
fn julia_q8_gguf_matches_llama_cpp() {
    matches_gguf_reference(
        "julia_gguf_q8",
        "ggml-org/Julia-1-GGUF",
        "Julia-1-Q8_0.gguf",
        0.02,
    );
}

#[test]
fn oscar_converted_gguf_matches_llama_cpp() {
    matches_gguf_reference(
        "oscar_gguf",
        "mgoeckel/oscar-1-17m",
        "oscar-1-17m-f32.gguf",
        1e-4,
    );
}
