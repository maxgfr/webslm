//! Training on a tiny random llama: gradients against finite differences of
//! the loss, a step lowering the loss, the norm bound, export and reload.

use std::collections::{BTreeMap, HashMap};

use pollster::block_on;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::source::FilesSource;
use webslm_core::{LoraAdapter, ModelConfig};
use webslm_cpu::CpuBackend;
use webslm_ops::conformance::random;

use super::*;

const VOCAB: usize = 40;
const HIDDEN: usize = 16;
const LAYERS: usize = 3;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const FFN: usize = 24;

/// A tiny llama (GQA, tied embeddings) as in-memory files.
pub(crate) fn tiny_llama(seed: u64) -> FilesSource {
    llama_files(&tiny_llama_tensors(seed))
}

type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// The weights of [`tiny_llama`].
fn tiny_llama_tensors(seed: u64) -> Tensors {
    let mut tensors = BTreeMap::new();
    let mut s = seed;
    let mut add = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
        s += 1;
        let n = shape.iter().product();
        let values = random(n, s, scale).iter().map(|v| v + offset).collect();
        tensors.insert(name, (shape, values));
    };
    add(
        "model.embed_tokens.weight".into(),
        vec![VOCAB, HIDDEN],
        1.0,
        0.0,
    );
    add("model.norm.weight".into(), vec![HIDDEN], 0.2, 1.0);
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        add(
            format!("{p}.input_layernorm.weight"),
            vec![HIDDEN],
            0.2,
            1.0,
        );
        add(
            format!("{p}.post_attention_layernorm.weight"),
            vec![HIDDEN],
            0.2,
            1.0,
        );
        for (name, out, inp) in [
            ("self_attn.q_proj", HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.k_proj", KV_HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.v_proj", KV_HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM),
            ("mlp.gate_proj", FFN, HIDDEN),
            ("mlp.up_proj", FFN, HIDDEN),
            ("mlp.down_proj", HIDDEN, FFN),
        ] {
            add(format!("{p}.{name}.weight"), vec![out, inp], 0.5, 0.0);
        }
    }
    tensors
}

/// A tiny llama checkpoint holding `tensors`.
fn llama_files(tensors: &Tensors) -> FilesSource {
    let config = serde_json::json!({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true,
        "max_position_embeddings": 64,
    });
    let weights = write_safetensors(tensors, &BTreeMap::new());
    let files: HashMap<String, Vec<u8>> = [
        ("config.json".to_owned(), config.to_string().into_bytes()),
        ("model.safetensors".to_owned(), weights),
    ]
    .into_iter()
    .collect();
    FilesSource::from(files)
}

pub(crate) fn load<B: TrainBackend>(
    source: &FilesSource,
    backend: B,
    options: TrainOptions,
) -> Result<Trainer<B>> {
    block_on(async {
        let config_bytes = webslm_core::WeightSource::read(source, "config.json", None).await?;
        let config = ModelConfig::from_slice(&config_bytes)?;
        let checkpoint = Checkpoint::open(source).await?;
        Trainer::load(&config, &checkpoint, backend, options).await
    })
}

fn examples(seed: u64, n: usize, len: usize) -> Vec<Example> {
    (0..n)
        .map(|i| {
            let ids = random(len, seed + i as u64, 1.0)
                .iter()
                .map(|v| ((v + 1.0) * 0.5 * (VOCAB - 1) as f32) as u32)
                .collect();
            Example {
                ids,
                weights: None,
                teacher: ExampleTeacher::None,
            }
        })
        .collect()
}

/// Every teacher kind, mixed lengths, weights, two groups.
fn groups() -> Vec<Group> {
    let mut a = examples(100, 3, 7);
    a[1].ids.truncate(5);
    a[1].weights = Some(vec![1.0, 0.0, 2.0, 0.5]);
    for e in &mut a {
        let n = e.ids.len() - 1;
        let k = 3;
        let mut ids = Vec::new();
        let mut probs = Vec::new();
        for t in 0..n {
            for j in 0..k {
                ids.push(((t * 7 + j * 11) % VOCAB) as u32);
                probs.push([0.5, 0.2, 0.1][j]);
            }
        }
        e.teacher = ExampleTeacher::TopK { k, ids, probs };
    }
    let mut b = examples(200, 3, 6);
    b[0].teacher = ExampleTeacher::Logits(random(5 * VOCAB, 7, 3.0));
    b[1].teacher = ExampleTeacher::Base;
    let fold = Group {
        examples: a,
        batch_size: 3,
        weight: 1.0,
        ce: 1.0,
        kl: 0.7,
        reduction: Reduction::Sequence,
        sampling: Sampling::Sequential,
    };
    let keep = Group {
        examples: b,
        batch_size: 3,
        weight: 0.5,
        ce: 0.3,
        kl: 1.0,
        reduction: Reduction::Token,
        sampling: Sampling::Sequential,
    };
    vec![fold, keep]
}

const BATCH: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)];

fn perturbed(delta: &Delta, module: &str, which: char, index: usize, h: f32) -> Delta {
    let mut d = delta.clone();
    for m in &mut d.matrices {
        if m.module != module {
            continue;
        }
        match (&mut m.values, which) {
            (DeltaValues::Lora { a, .. }, 'A') => a[index] += h,
            (DeltaValues::Lora { b, .. }, 'B') => b[index] += h,
            (DeltaValues::Dense(v), _) => v[index] += h,
            _ => {}
        }
    }
    d
}

/// Checks a few coordinates of each gradient against central differences of
/// the loss.
fn check_finite_differences(method: TrainMethod, targets: &[&str], layers: Vec<usize>) {
    let source = tiny_llama(1);
    let params = TrainParams {
        method,
        targets: targets.iter().map(|s| (*s).to_owned()).collect(),
        layers: Some(layers),
    };
    let mut options = TrainOptions::new(params.clone(), 10);
    let mut trainer = load(&source, CpuBackend, options.clone()).unwrap();
    // Start from non-zero values (B = 0 would hide the gradient of A).
    let mut start = block_on(trainer.delta()).unwrap();
    for (i, m) in start.matrices.iter_mut().enumerate() {
        match &mut m.values {
            DeltaValues::Lora { b, .. } => *b = random(b.len(), 50 + i as u64, 0.3),
            DeltaValues::Dense(d) => *d = random(d.len(), 50 + i as u64, 0.1),
        }
    }
    options.init = Some(start.clone());
    trainer = load(&source, CpuBackend, options.clone()).unwrap();
    trainer.set_groups(groups()).unwrap();
    let (_, grads) = block_on(trainer.gradients(&BATCH)).unwrap();
    let h = 1e-2f32;
    for m in &start.matrices {
        let parts: Vec<(char, usize)> = match &m.values {
            DeltaValues::Lora { a, b, .. } => vec![('A', a.len()), ('B', b.len())],
            DeltaValues::Dense(d) => vec![('D', d.len())],
        };
        for (which, len) in parts {
            let name = match which {
                'A' => format!("{}.lora_A", m.module),
                'B' => format!("{}.lora_B", m.module),
                _ => format!("{}.delta", m.module),
            };
            let g = &grads[&name];
            assert!(g.iter().any(|v| v.abs() > 1e-4), "{name}: zero gradient");
            for index in [0, len / 3, len - 1] {
                let loss_at = |h: f32| {
                    let mut o = options.clone();
                    o.init = Some(perturbed(&start, &m.module, which, index, h));
                    let mut t = load(&source, CpuBackend, o).unwrap();
                    t.set_groups(groups()).unwrap();
                    f64::from(block_on(t.gradients(&BATCH)).unwrap().0)
                };
                let fd = (loss_at(h) - loss_at(-h)) / (2.0 * f64::from(h));
                let an = f64::from(g[index]);
                assert!(
                    (fd - an).abs() <= 2e-3 + 2e-2 * an.abs(),
                    "{name}[{index}]: analytic {an}, finite difference {fd}"
                );
            }
        }
    }
}

#[test]
fn lora_gradients_match_finite_differences() {
    check_finite_differences(
        TrainMethod::Lora {
            rank: 2,
            alpha: 4.0,
        },
        &["q_proj", "v_proj", "mlp"],
        vec![1, 2],
    );
}

#[test]
fn dense_gradients_match_finite_differences() {
    check_finite_differences(
        TrainMethod::Full,
        &["k_proj", "o_proj", "down_proj"],
        vec![0, 2],
    );
}

#[test]
fn training_lowers_the_loss_and_exports_an_adapter() {
    let source = tiny_llama(3);
    let params = TrainParams {
        method: TrainMethod::Lora {
            rank: 4,
            alpha: 8.0,
        },
        targets: vec!["all".into()],
        layers: None,
    };
    let mut options = TrainOptions::new(params, 30);
    options.optimizer.lr = 1e-2;
    options.micro_batch = Some(2);
    let mut trainer = load(&source, CpuBackend, options).unwrap();
    let mut group = Group::new(examples(9, 4, 8), 4);
    group.sampling = Sampling::Sequential;
    trainer.set_groups(vec![group]).unwrap();
    let first = block_on(trainer.step()).unwrap();
    let mut last = first.clone();
    for _ in 1..30 {
        last = block_on(trainer.step()).unwrap();
    }
    assert!(
        last.loss < first.loss * 0.5,
        "{} -> {}",
        first.loss,
        last.loss
    );
    assert_eq!(
        last.lr,
        OptimizerOptions {
            lr: 1e-2,
            ..Default::default()
        }
        .lr_at(29, 30)
    );

    // The adapter reloads through the PEFT loader, every module present.
    let delta = block_on(trainer.delta()).unwrap();
    let files: FilesSource = delta.peft_files(None).unwrap().into_iter().collect();
    let adapter = block_on(LoraAdapter::load(&files)).unwrap();
    assert_eq!(adapter.modules().len(), LAYERS * 7);
    let back = Delta::from_lora_adapter(&adapter);
    for b in &delta.matrices {
        let a = back.matrices.iter().find(|a| a.module == b.module).unwrap();
        assert_eq!(a.dense(), b.dense(), "{}", b.module);
    }
}

#[test]
fn dense_deltas_export_as_an_exact_adapter() {
    let source = tiny_llama(4);
    let params = TrainParams {
        method: TrainMethod::Full,
        targets: vec!["gate_proj".into(), "down_proj".into(), "q_proj".into()],
        layers: Some(vec![2]),
    };
    let mut options = TrainOptions::new(params, 5);
    options.optimizer.lr = 1e-2;
    let mut trainer = load(&source, CpuBackend, options).unwrap();
    trainer
        .set_groups(vec![Group::new(examples(5, 2, 6), 2)])
        .unwrap();
    for _ in 0..3 {
        block_on(trainer.step()).unwrap();
    }
    let delta = block_on(trainer.delta()).unwrap();
    assert_eq!(delta.matrices.len(), 3);
    let files: FilesSource = delta.peft_files(None).unwrap().into_iter().collect();
    let adapter = block_on(LoraAdapter::load(&files)).unwrap();
    for m in &delta.matrices {
        let module = adapter.module(&m.module).unwrap();
        let mut w = vec![0f32; m.out_features * m.in_features];
        module.merge_into(&mut w, 1.0);
        assert_eq!(w, m.dense(), "{}", m.module);
    }
}

/// Logits at each position of a fixed prompt, one token at a time after
/// a prefill.
fn inference_logits(lm: &crate::LanguageModel<CpuBackend>) -> Vec<f32> {
    let tokens = [5u32, 7, 20, 13, 32, 9, 1, 38];
    let mut state = lm.model.new_state().unwrap();
    let mut out = block_on(lm.model.forward(&mut state, &tokens[..4], 0)).unwrap();
    for (i, &t) in tokens.iter().enumerate().skip(4) {
        out.extend(block_on(lm.model.forward(&mut state, &[t], i)).unwrap());
    }
    out
}

/// A trained delta applied through the inference adapter path at scale
/// `a` gives the model whose weights are `W + a·Δ`, for LoRA and dense
/// deltas, merged or not.
#[test]
fn trained_deltas_apply_at_any_scale() {
    use crate::{AdapterMode, LoadOptions};
    use webslm_core::WeightFormat;
    let seed = 11;
    let with_tokenizer = |mut files: FilesSource| {
        files.insert("tokenizer.json", crate::tests::tokenizer_json());
        files
    };
    let base = with_tokenizer(tiny_llama(seed));
    let methods = [
        (
            TrainMethod::Lora {
                rank: 4,
                alpha: 8.0,
            },
            vec!["all".to_owned()],
        ),
        (
            TrainMethod::Full,
            vec![
                "k_proj".to_owned(),
                "o_proj".to_owned(),
                "up_proj".to_owned(),
            ],
        ),
    ];
    for (method, targets) in methods {
        let params = TrainParams {
            method,
            targets,
            layers: Some(vec![0, 2]),
        };
        let mut options = TrainOptions::new(params, 4);
        options.optimizer.lr = 2e-2;
        let mut trainer = load(&base, CpuBackend, options).unwrap();
        trainer
            .set_groups(vec![Group::new(examples(7, 4, 8), 4)])
            .unwrap();
        for _ in 0..4 {
            block_on(trainer.step()).unwrap();
        }
        let delta = block_on(trainer.delta()).unwrap();
        let files: FilesSource = delta.peft_files(None).unwrap().into_iter().collect();
        let adapter = block_on(LoraAdapter::load(&files)).unwrap();
        for mode in [AdapterMode::Unmerged, AdapterMode::Merged] {
            let load_options = LoadOptions {
                weight_format: WeightFormat::F32,
                context_length: Some(64),
                adapter_mode: mode,
                ..LoadOptions::default()
            };
            let plain = inference_logits(&crate::tests::load_lm(&base, load_options.clone()));
            for a in [1.0f32, 0.5, 0.25] {
                let mut tensors = tiny_llama_tensors(seed);
                for m in &delta.matrices {
                    let (_, w) = tensors.get_mut(&format!("{}.weight", m.module)).unwrap();
                    for (w, d) in w.iter_mut().zip(m.dense()) {
                        *w += a * d;
                    }
                }
                let expected = inference_logits(&crate::tests::load_lm(
                    &with_tokenizer(llama_files(&tensors)),
                    load_options.clone(),
                ));
                let lm = crate::tests::load_lm(&base, load_options.clone());
                block_on(lm.apply_adapter(&base, &adapter, a)).unwrap();
                let got = inference_logits(&lm);
                let moved = crate::tests::max_diff(&expected, &plain);
                let diff = crate::tests::max_diff(&got, &expected);
                assert!(moved > 1e-2, "{method:?} a={a}: the delta changes nothing");
                assert!(
                    diff < 1e-4 * (1.0 + moved),
                    "{method:?} {mode:?} a={a}: {diff} (delta moved the logits by {moved})"
                );
            }
        }
    }
}

#[test]
fn the_norm_bound_caps_every_matrix() {
    let source = tiny_llama(5);
    for method in [
        TrainMethod::Full,
        TrainMethod::Lora {
            rank: 2,
            alpha: 2.0,
        },
    ] {
        let params = TrainParams {
            method,
            targets: vec!["mlp".into()],
            layers: Some(vec![1]),
        };
        let mut options = TrainOptions::new(params, 5);
        options.optimizer.lr = 0.1;
        options.max_norm_ratio = Some(0.01);
        let mut trainer = load(&source, CpuBackend, options).unwrap();
        trainer
            .set_groups(vec![Group::new(examples(6, 2, 6), 2)])
            .unwrap();
        let mut clamped = 0;
        for _ in 0..3 {
            let r = block_on(trainer.step()).unwrap();
            clamped += r.clamped;
            for (module, ratio) in &r.norm_ratios {
                assert!(*ratio <= 0.01 * 1.0001, "{module}: {ratio}");
            }
        }
        assert!(clamped > 0, "{method:?}");
        // The bound holds on the values read back.
        let delta = block_on(trainer.delta()).unwrap();
        let ckpt = block_on(Checkpoint::open(&source)).unwrap();
        for m in &delta.matrices {
            let w = block_on(ckpt.read_f32(&format!("{}.weight", m.module))).unwrap();
            let ratio = sq_norm(&m.dense()).sqrt() / sq_norm(&w).sqrt();
            assert!(ratio <= 0.01 * 1.001, "{}: {ratio}", m.module);
        }
    }
}

#[test]
fn micro_batches_and_checkpointing_do_not_change_the_step() {
    let source = tiny_llama(6);
    let params = TrainParams {
        method: TrainMethod::Lora {
            rank: 2,
            alpha: 2.0,
        },
        targets: vec!["all".into()],
        layers: Some(vec![1, 2]),
    };
    let run = |micro: Option<usize>, checkpointing: bool| {
        let mut options = TrainOptions::new(params.clone(), 4);
        options.micro_batch = micro;
        options.checkpointing = checkpointing;
        let mut t = load(&source, CpuBackend, options).unwrap();
        t.set_groups(groups()).unwrap();
        let mut losses = Vec::new();
        for _ in 0..2 {
            losses.push(block_on(t.step()).unwrap().loss);
        }
        (losses, block_on(t.delta()).unwrap())
    };
    let (l1, d1) = run(None, true);
    let (l2, d2) = run(Some(1), false);
    for (a, b) in l1.iter().zip(&l2) {
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{a} vs {b}");
    }
    for (a, b) in d1.matrices.iter().zip(&d2.matrices) {
        for (x, y) in a.dense().iter().zip(b.dense()) {
            assert!((x - y).abs() <= 1e-5, "{}: {x} vs {y}", a.module);
        }
    }
}

#[test]
fn schedules() {
    let o = OptimizerOptions {
        lr: 1.0,
        warmup_steps: 2,
        ..Default::default()
    };
    assert_eq!(o.lr_at(0, 10), 0.0);
    assert_eq!(o.lr_at(1, 10), 0.5);
    assert_eq!(o.lr_at(2, 10), 1.0);
    assert!((o.lr_at(6, 10) - 0.5).abs() < 1e-6);
    // neoteny: 0.5 · lr · (1 + cos(π · step / steps)).
    let n = OptimizerOptions::default();
    for step in [0, 7, 399] {
        let expected = 0.5 * 5e-4 * (1.0 + (std::f64::consts::PI * step as f64 / 400.0).cos());
        assert!((f64::from(n.lr_at(step, 400)) - expected).abs() < 1e-9);
    }
}

#[test]
fn rejects_bad_inputs() {
    let source = tiny_llama(7);
    let params = |targets: &[&str], layers: Option<Vec<usize>>| TrainParams {
        method: TrainMethod::Full,
        targets: targets.iter().map(|s| (*s).to_owned()).collect(),
        layers,
    };
    assert!(
        load(
            &source,
            CpuBackend,
            TrainOptions::new(params(&["nope"], None), 1)
        )
        .is_err()
    );
    assert!(
        load(
            &source,
            CpuBackend,
            TrainOptions::new(params(&["mlp"], Some(vec![9])), 1)
        )
        .is_err()
    );
    let mut t = load(
        &source,
        CpuBackend,
        TrainOptions::new(params(&["mlp"], None), 1),
    )
    .unwrap();
    let mut bad = examples(1, 1, 4);
    bad[0].ids[2] = VOCAB as u32;
    assert!(t.set_groups(vec![Group::new(bad, 1)]).is_err());
    let mut bad = examples(1, 1, 4);
    bad[0].weights = Some(vec![1.0]);
    assert!(t.set_groups(vec![Group::new(bad, 1)]).is_err());
    assert!(block_on(t.step()).is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_steps_match_the_cpu() {
    let Ok(gpu) = block_on(webslm_gpu::GpuBackend::new()) else {
        eprintln!("SKIPPED: no GPU");
        return;
    };
    let source = tiny_llama(8);
    for method in [
        TrainMethod::Full,
        TrainMethod::Lora {
            rank: 2,
            alpha: 4.0,
        },
    ] {
        let params = TrainParams {
            method,
            targets: vec!["all".into()],
            layers: Some(vec![1, 2]),
        };
        let mut options = TrainOptions::new(params, 3);
        options.optimizer.lr = 1e-2;
        options.max_norm_ratio = Some(0.5);
        let mut cpu = load(&source, CpuBackend, options.clone()).unwrap();
        let mut gpu = load(&source, gpu.clone(), options).unwrap();
        cpu.set_groups(groups()).unwrap();
        gpu.set_groups(groups()).unwrap();
        for _ in 0..3 {
            let a = block_on(cpu.step()).unwrap();
            let b = block_on(gpu.step()).unwrap();
            assert!(
                (a.loss - b.loss).abs() <= 1e-4 * a.loss.abs().max(1.0),
                "{} vs {}",
                a.loss,
                b.loss
            );
        }
        let da = block_on(cpu.delta()).unwrap();
        let db = block_on(gpu.delta()).unwrap();
        for (a, b) in da.matrices.iter().zip(&db.matrices) {
            for (x, y) in a.dense().iter().zip(b.dense()) {
                assert!((x - y).abs() <= 1e-4, "{}: {x} vs {y}", a.module);
            }
        }
    }
}
