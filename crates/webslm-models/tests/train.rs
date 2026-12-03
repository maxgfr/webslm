//! Training parity against PyTorch.
//!
//! `fixtures/golden/train.json` (`scripts/fixtures/make_train_fixtures.py`)
//! describes a tiny random llama (grouped-query attention, tied
//! embeddings) by the seeds of its tensors, rebuilt here with the same
//! generator (`webslm_ops::conformance::random`), and two training cases
//! computed by `transformers` with neoteny-style hooks:
//!
//! - `lora_topk_base`: LoRA (rank 4, alpha 8) on q, v, gate, up and down of
//!   layers 1 and 2; a group of three sequences with top-4 teachers and the
//!   coarse KL plus cross-entropy weighted per token (one weight zero),
//!   summed per sequence and averaged; a group of two sequences whose
//!   teacher is the base model (KL only) at weight 0.5;
//! - `full_ce_logits`: dense deltas of k, o and down of layers 0 and 2;
//!   cross-entropy (0.7) and KL against full teacher logits (1.3), one
//!   sequence without a teacher, token mean, weight decay.
//!
//! Each case checks the objective, every gradient, and the parameters
//! after one AdamW step and neoteny's norm anchor (with a bound that clamps
//! about half of the matrices).
//!
//! Tolerances (both sides in f32): the loss within 1e-5 relative; each
//! gradient value within `1e-4 · max|g| + 1e-3 · |g|` of PyTorch's (the
//! largest differences seen are about 1e-6 of the largest value); the
//! parameters after the step within `2e-6 + s · 1e-5 · max|g|` absolute
//! (steps of 1e-2 and 3e-3), where `s = lr · eps / (|g| + eps)²` is the
//! sensitivity of the first Adam step, `lr · g / (|g| + eps)`, to its
//! gradient: on gradients near `eps` the step amplifies f32 noise (the
//! kernels of each target sum in their own order), elsewhere it is about
//! `lr · sign(g)` whatever the noise.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use pollster::block_on;
use serde_json::Value;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::{FilesSource, ModelConfig};
use webslm_cpu::CpuBackend;
use webslm_models::train::{
    Delta, DeltaMatrix, DeltaValues, Example, ExampleTeacher, Group, OptimizerOptions, Reduction,
    Sampling, Schedule, TrainMethod, TrainOptions, TrainParams, Trainer, write_safetensors,
};
use webslm_ops::conformance::random;
use webslm_ops::train::TrainBackend;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/train.json");
    let text = std::fs::read_to_string(&path).expect("read fixtures/golden/train.json");
    serde_json::from_str(&text).expect("parse train.json")
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number") as f32)
        .collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("integer") as usize)
        .collect()
}

/// The checkpoint the fixture describes.
fn checkpoint(f: &Value) -> FilesSource {
    let mut tensors = BTreeMap::new();
    for spec in f["tensors"].as_array().expect("tensors") {
        let shape = usizes(&spec["shape"]);
        let n = shape.iter().product();
        let offset = spec["offset"].as_f64().expect("offset") as f32;
        let values = random(
            n,
            spec["seed"].as_u64().expect("seed"),
            spec["scale"].as_f64().expect("scale") as f32,
        )
        .iter()
        .map(|v| v + offset)
        .collect();
        tensors.insert(
            spec["name"].as_str().expect("name").to_owned(),
            (shape, values),
        );
    }
    let files: HashMap<String, Vec<u8>> = [
        (
            "config.json".to_owned(),
            f["config"].to_string().into_bytes(),
        ),
        (
            "model.safetensors".to_owned(),
            write_safetensors(&tensors, &BTreeMap::new()),
        ),
    ]
    .into_iter()
    .collect();
    FilesSource::from(files)
}

const PROJ: [(&str, &str); 7] = [
    ("q_proj", "self_attn.q_proj"),
    ("k_proj", "self_attn.k_proj"),
    ("v_proj", "self_attn.v_proj"),
    ("o_proj", "self_attn.o_proj"),
    ("gate_proj", "mlp.gate_proj"),
    ("up_proj", "mlp.up_proj"),
    ("down_proj", "mlp.down_proj"),
];

fn shape_of(f: &Value, module: &str) -> [usize; 2] {
    let name = format!("{module}.weight");
    let spec = f["tensors"]
        .as_array()
        .expect("tensors")
        .iter()
        .find(|s| s["name"] == name.as_str())
        .expect("tensor spec");
    let s = usizes(&spec["shape"]);
    [s[0], s[1]]
}

struct Case {
    options: TrainOptions,
    groups: Vec<Group>,
    batch: Vec<(usize, usize)>,
}

fn case(f: &Value, c: &Value) -> Case {
    let m = &c["method"];
    let targets: Vec<String> = m["targets"]
        .as_array()
        .expect("targets")
        .iter()
        .map(|t| t.as_str().expect("target").to_owned())
        .collect();
    let layers = usizes(&m["layers"]);
    let lora = m["kind"] == "lora";
    let method = if lora {
        TrainMethod::Lora {
            rank: m["rank"].as_u64().expect("rank") as usize,
            alpha: m["alpha"].as_f64().expect("alpha") as f32,
        }
    } else {
        TrainMethod::Full
    };
    // The initial values, from the fixture's seeds.
    let mut matrices = Vec::new();
    for &layer in &layers {
        for t in &targets {
            let suffix = PROJ.iter().find(|(s, _)| s == t).expect("projection").1;
            let module = format!("model.layers.{layer}.{suffix}");
            let [out_features, in_features] = shape_of(f, &module);
            let init = &c["init"][&module];
            let r = |seed: &str, scale: &str, n: usize| {
                random(
                    n,
                    init[seed].as_u64().expect("seed"),
                    init[scale].as_f64().expect("scale") as f32,
                )
            };
            let values = match method {
                TrainMethod::Lora { rank, alpha } => DeltaValues::Lora {
                    a: r("a_seed", "a_scale", rank * in_features),
                    b: r("b_seed", "b_scale", out_features * rank),
                    rank,
                    scaling: alpha / rank as f32,
                },
                TrainMethod::Full => {
                    DeltaValues::Dense(r("d_seed", "d_scale", out_features * in_features))
                }
            };
            matrices.push(DeltaMatrix {
                module,
                out_features,
                in_features,
                values,
            });
        }
    }
    let alpha = match method {
        TrainMethod::Lora { alpha, .. } => alpha,
        TrainMethod::Full => 1.0,
    };
    let o = &c["optimizer"];
    let num = |v: &Value| v.as_f64().expect("number") as f32;
    let mut options = TrainOptions::new(
        TrainParams {
            method,
            targets,
            layers: Some(layers),
        },
        c["steps"].as_u64().expect("steps") as usize,
    );
    options.optimizer = OptimizerOptions {
        lr: num(&o["lr"]),
        beta1: num(&o["beta1"]),
        beta2: num(&o["beta2"]),
        eps: num(&o["eps"]),
        weight_decay: num(&o["weight_decay"]),
        warmup_steps: 0,
        schedule: Schedule::Cosine,
    };
    options.max_norm_ratio = Some(num(&c["norm_ratio"]));
    options.init = Some(Delta { matrices, alpha });

    let vocab = f["config"]["vocab_size"].as_u64().expect("vocab") as usize;
    let mut groups = Vec::new();
    let mut batch = Vec::new();
    for (gi, g) in c["groups"].as_array().expect("groups").iter().enumerate() {
        let mut examples = Vec::new();
        for (ei, e) in g["examples"]
            .as_array()
            .expect("examples")
            .iter()
            .enumerate()
        {
            let ids: Vec<u32> = usizes(&e["ids"]).iter().map(|&i| i as u32).collect();
            let n = ids.len() - 1;
            let t = &e["teacher"];
            let teacher = match t["kind"].as_str() {
                None => ExampleTeacher::None,
                Some("base") => ExampleTeacher::Base,
                Some("topk") => ExampleTeacher::TopK {
                    k: t["k"].as_u64().expect("k") as usize,
                    ids: usizes(&t["ids"]).iter().map(|&i| i as u32).collect(),
                    probs: f32s(&t["probs"]),
                },
                Some("logits") => ExampleTeacher::Logits(random(
                    n * vocab,
                    t["seed"].as_u64().expect("seed"),
                    num(&t["scale"]),
                )),
                Some(other) => panic!("teacher {other}"),
            };
            examples.push(Example {
                ids,
                weights: e.get("weights").map(f32s),
                teacher,
            });
            batch.push((gi, ei));
        }
        groups.push(Group {
            batch_size: examples.len(),
            examples,
            weight: num(&g["weight"]),
            ce: num(&g["ce"]),
            kl: num(&g["kl"]),
            reduction: if g["reduction"] == "sequence" {
                Reduction::Sequence
            } else {
                Reduction::Token
            },
            sampling: Sampling::Sequential,
        });
    }
    Case {
        options,
        groups,
        batch,
    }
}

fn check_case<B: TrainBackend>(f: &Value, c: &Value, backend: B, label: &str) {
    let name = format!("{label} {}", c["name"].as_str().expect("name"));
    let source = checkpoint(f);
    let setup = case(f, c);
    let mut trainer = block_on(async {
        let config = ModelConfig::from_slice(f["config"].to_string().as_bytes())?;
        let ckpt = Checkpoint::open(&source).await?;
        Trainer::load(&config, &ckpt, backend, setup.options.clone()).await
    })
    .expect("load trainer");
    trainer.set_groups(setup.groups).expect("set groups");
    let expected = &c["expected"];

    let (loss, grads) = block_on(trainer.gradients(&setup.batch)).expect("gradients");
    let want = expected["loss"].as_f64().expect("loss") as f32;
    assert!(
        (loss - want).abs() <= 1e-5 * want.abs(),
        "{name}: loss {loss}, PyTorch {want}"
    );
    let mut worst = 0f32;
    for (param, values) in expected["grads"].as_object().expect("grads") {
        let want = f32s(values);
        let got = &grads[param];
        let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let err = (g - w).abs();
            worst = worst.max(err / max);
            assert!(
                err <= 1e-4 * max + 1e-3 * w.abs(),
                "{name}: grad {param}[{i}] {g}, PyTorch {w} (max {max})"
            );
        }
    }
    eprintln!(
        "{name}: loss {loss} (PyTorch {want}), largest gradient difference {worst:.2e} of the largest value"
    );

    let report = block_on(trainer.step_on(&setup.batch)).expect("step");
    assert!((report.loss - loss).abs() <= 1e-6 * loss.abs());
    let groups_want = f32s(&expected["group_losses"]);
    for (g, w) in report.group_losses.iter().zip(&groups_want) {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs(),
            "{name}: group loss {g}, PyTorch {w}"
        );
    }
    assert_eq!(
        report.clamped as u64,
        expected["clamped"].as_u64().expect("clamped"),
        "{name}: matrices clamped"
    );
    let delta = block_on(trainer.delta()).expect("delta");
    let (lr, eps) = (setup.options.optimizer.lr, setup.options.optimizer.eps);
    let mut worst = 0f32;
    let mut relaxed = 0;
    for (param, values) in expected["after_step"].as_object().expect("after_step") {
        let want = f32s(values);
        let grad = f32s(&expected["grads"][param]);
        let gmax = grad.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (module, part) = param.rsplit_once('.').expect("parameter name");
        let m = delta
            .matrices
            .iter()
            .find(|m| m.module == module)
            .expect("trained module");
        let got = match (&m.values, part) {
            (DeltaValues::Lora { a, .. }, "lora_A") => a,
            (DeltaValues::Lora { b, .. }, "lora_B") => b,
            (DeltaValues::Dense(d), "delta") => d,
            _ => panic!("{param}"),
        };
        for (i, ((&g, &w), &gr)) in got.iter().zip(&want).zip(&grad).enumerate() {
            let sensitivity = lr * eps / (gr.abs() + eps).powi(2);
            let tolerance = 2e-6 + sensitivity * 1e-5 * gmax;
            let err = (g - w).abs();
            if tolerance > 4e-6 {
                relaxed += 1;
            } else {
                worst = worst.max(err);
            }
            assert!(
                err <= tolerance,
                "{name}: {param}[{i}] after the step {g}, PyTorch {w} (gradient {gr}, tolerance {tolerance:.1e})"
            );
        }
    }
    eprintln!(
        "{name}: after one AdamW step, largest difference {worst:.2e} ({relaxed} values with gradients near eps checked more loosely)"
    );
}

#[test]
fn cpu_matches_pytorch() {
    let f = fixture();
    for c in f["cases"].as_array().expect("cases") {
        check_case(&f, c, CpuBackend, "cpu");
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_matches_pytorch() {
    let Ok(gpu) = block_on(webslm_gpu::GpuBackend::new()) else {
        eprintln!("SKIPPED: no GPU");
        return;
    };
    let f = fixture();
    for c in f["cases"].as_array().expect("cases") {
        check_case(&f, c, gpu.clone(), "gpu");
    }
}
