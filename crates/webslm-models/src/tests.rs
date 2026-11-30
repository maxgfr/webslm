//! Unit tests on tiny synthetic checkpoints.

use std::rc::Rc;

use pollster::block_on;
use serde_json::json;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::{ChatMessage, FilesSource, ModelConfig, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_ops::conformance::random;

use super::*;

mod controls;

const HIDDEN: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const FFN: usize = 96;
const VOCAB: usize = 259;

/// Serializes F32 tensors into a safetensors file.
pub(crate) fn safetensors(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let json = serde_json::to_vec(&header).unwrap();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json);
    file.extend(data);
    file
}

struct Builder {
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    seed: u64,
}

impl Builder {
    fn add(&mut self, name: &str, shape: &[usize], scale: f32) {
        self.seed += 1;
        let n = shape.iter().product();
        self.tensors
            .push((name.to_owned(), shape.to_vec(), random(n, self.seed, scale)));
    }

    fn norm(&mut self, name: &str, n: usize) {
        self.seed += 1;
        let values = random(n, self.seed, 0.2).iter().map(|v| 1.0 + v).collect();
        self.tensors.push((name.to_owned(), vec![n], values));
    }

    fn attention(&mut self, p: &str, out: &str, q_norm: Option<(&str, &str)>) {
        self.add(
            &format!("{p}.self_attn.q_proj.weight"),
            &[HEADS * HEAD_DIM, HIDDEN],
            0.2,
        );
        self.add(
            &format!("{p}.self_attn.k_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            0.2,
        );
        self.add(
            &format!("{p}.self_attn.v_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            0.2,
        );
        self.add(
            &format!("{p}.self_attn.{out}.weight"),
            &[HIDDEN, HEADS * HEAD_DIM],
            0.2,
        );
        if let Some((qn, kn)) = q_norm {
            self.norm(&format!("{p}.self_attn.{qn}.weight"), HEAD_DIM);
            self.norm(&format!("{p}.self_attn.{kn}.weight"), HEAD_DIM);
        }
    }
}

/// A byte-level BPE tokenizer with ChatML special tokens (ids 256..259).
fn tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    let mut next = 256u32;
    for b in 0u32..256 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(next).unwrap();
            next += 1;
            c
        };
        vocab.insert(c.to_string(), json!(b));
    }
    let special = |id: u32, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": true})
    };
    json!({
        "version": "1.0",
        "added_tokens": [special(256, "<|im_start|>"), special(257, "<|im_end|>"), special(258, "<|endoftext|>")],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": []}
    })
    .to_string()
}

const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

pub(crate) fn llama_checkpoint() -> FilesSource {
    let mut b = Builder {
        tensors: Vec::new(),
        seed: 0,
    };
    b.add("model.embed_tokens.weight", &[VOCAB, HIDDEN], 1.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        b.norm(&format!("{p}.input_layernorm.weight"), HIDDEN);
        b.norm(&format!("{p}.post_attention_layernorm.weight"), HIDDEN);
        b.attention(&p, "o_proj", Some(("q_norm", "k_norm")));
        b.add(&format!("{p}.mlp.gate_proj.weight"), &[FFN, HIDDEN], 0.2);
        b.add(&format!("{p}.mlp.up_proj.weight"), &[FFN, HIDDEN], 0.2);
        b.add(&format!("{p}.mlp.down_proj.weight"), &[HIDDEN, FFN], 0.2);
    }
    b.norm("model.norm.weight", HIDDEN);
    // Unused tensors must not be read.
    b.add("mtp.unused.weight", &[4, 4], 1.0);

    let mut source = FilesSource::new();
    source.insert("model.safetensors", safetensors(&b.tensors));
    source.insert(
        "config.json",
        json!({"model_type": "qwen3", "hidden_size": HIDDEN, "num_hidden_layers": 2,
               "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
               "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": true,
               "eos_token_id": 258})
        .to_string(),
    );
    source.insert("tokenizer.json", tokenizer_json());
    source.insert(
        "tokenizer_config.json",
        json!({"chat_template": CHATML, "eos_token": "<|im_end|>"}).to_string(),
    );
    source
}

pub(crate) fn lfm2_checkpoint() -> FilesSource {
    let mut b = Builder {
        tensors: Vec::new(),
        seed: 100,
    };
    b.add("model.embed_tokens.weight", &[VOCAB, HIDDEN], 1.0);
    let types = ["conv", "full_attention", "conv"];
    for (i, kind) in types.iter().enumerate() {
        let p = format!("model.layers.{i}");
        b.norm(&format!("{p}.operator_norm.weight"), HIDDEN);
        b.norm(&format!("{p}.ffn_norm.weight"), HIDDEN);
        if *kind == "conv" {
            b.add(
                &format!("{p}.conv.in_proj.weight"),
                &[3 * HIDDEN, HIDDEN],
                0.2,
            );
            b.add(&format!("{p}.conv.conv.weight"), &[HIDDEN, 1, 3], 0.5);
            b.add(&format!("{p}.conv.out_proj.weight"), &[HIDDEN, HIDDEN], 0.2);
        } else {
            b.attention(&p, "out_proj", Some(("q_layernorm", "k_layernorm")));
        }
        b.add(&format!("{p}.feed_forward.w1.weight"), &[FFN, HIDDEN], 0.2);
        b.add(&format!("{p}.feed_forward.w3.weight"), &[FFN, HIDDEN], 0.2);
        b.add(&format!("{p}.feed_forward.w2.weight"), &[HIDDEN, FFN], 0.2);
    }
    b.norm("model.embedding_norm.weight", HIDDEN);

    let mut source = FilesSource::new();
    source.insert("model.safetensors", safetensors(&b.tensors));
    source.insert(
        "config.json",
        json!({"model_type": "lfm2", "hidden_size": HIDDEN, "num_hidden_layers": 3,
               "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "norm_eps": 1e-5,
               "conv_L_cache": 3, "conv_bias": false, "layer_types": types,
               "intermediate_size": 12345, "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"},
               "tie_embedding": true, "eos_token_id": 257})
        .to_string(),
    );
    source.insert("tokenizer.json", tokenizer_json());
    source.insert("chat_template.jinja", CHATML.to_owned());
    source.insert(
        "tokenizer_config.json",
        json!({"eos_token": "<|im_end|>", "bos_token": "<|startoftext|>"}).to_string(),
    );
    source
}

fn load_text(source: &FilesSource, format: WeightFormat) -> TextModel<CpuBackend> {
    let config = ModelConfig::from_slice(
        &block_on(webslm_core::WeightSource::read(source, "config.json", None)).unwrap(),
    )
    .unwrap();
    let checkpoint = block_on(Checkpoint::open(source)).unwrap();
    let options = LoadOptions {
        weight_format: format,
        context_length: Some(64),
        ..LoadOptions::default()
    };
    block_on(TextModel::load(&config, &checkpoint, CpuBackend, &options)).unwrap()
}

pub(crate) fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Prefilling everything at once must match prefill + token-by-token decode.
fn check_incremental(model: &TextModel<CpuBackend>) {
    let tokens = [5u32, 77, 200, 13, 42, 9, 101];
    let mut full = model.new_state().unwrap();
    let expected = block_on(model.forward(&mut full, &tokens, 0)).unwrap();
    assert_eq!(expected.len(), VOCAB);

    let mut state = model.new_state().unwrap();
    block_on(model.forward(&mut state, &tokens[..2], 0)).unwrap();
    let mut last = Vec::new();
    for (i, &t) in tokens.iter().enumerate().skip(2) {
        last = block_on(model.forward(&mut state, &[t], i)).unwrap();
    }
    assert!(
        max_diff(&last, &expected) < 1e-4,
        "diff {}",
        max_diff(&last, &expected)
    );
    assert_eq!(state.tokens(), tokens);
}

#[test]
fn llama_like_decode_matches_prefill() {
    let model = load_text(&llama_checkpoint(), WeightFormat::F32);
    assert_eq!(model.architecture(), Architecture::Qwen3);
    assert!(model.ties_embeddings());
    assert!(!model.has_recurrent_state());
    check_incremental(&model);
}

#[test]
fn lfm2_decode_matches_prefill() {
    let model = load_text(&lfm2_checkpoint(), WeightFormat::F32);
    assert_eq!(model.layers().len(), 3);
    // The FFN width comes from the weights, not from `intermediate_size`.
    assert_eq!(model.layers()[0].mlp().intermediate_size(), FFN);
    assert!(model.has_recurrent_state());
    check_incremental(&model);
}

#[test]
fn quantized_models_stay_close_to_f32() {
    for source in [llama_checkpoint(), lfm2_checkpoint()] {
        let reference = load_text(&source, WeightFormat::F32);
        let tokens = [1u32, 2, 3, 4, 5];
        let mut state = reference.new_state().unwrap();
        let expected = block_on(reference.forward(&mut state, &tokens, 0)).unwrap();
        let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (format, tolerance) in [
            (WeightFormat::BF16, 0.02),
            (WeightFormat::Q8_0, 0.03),
            (WeightFormat::Q4_0, 0.25),
        ] {
            let model = load_text(&source, format);
            assert_eq!(model.weight_format(), format);
            let mut state = model.new_state().unwrap();
            let got = block_on(model.forward(&mut state, &tokens, 0)).unwrap();
            let rel = max_diff(&got, &expected) / scale;
            assert!(rel < tolerance, "{format}: relative error {rel}");
        }
    }
}

#[test]
fn rewinding_and_position_checks() {
    let model = load_text(&llama_checkpoint(), WeightFormat::F32);
    let mut state = model.new_state().unwrap();
    let a = block_on(model.forward(&mut state, &[1, 2, 3], 0)).unwrap();
    // Wrong start position.
    assert!(block_on(model.forward(&mut state, &[4], 1)).is_err());
    assert!(model.truncate_state(&mut state, 2));
    let b = block_on(model.forward(&mut state, &[3], 2)).unwrap();
    assert!(max_diff(&a, &b) < 1e-5);

    let lfm = load_text(&lfm2_checkpoint(), WeightFormat::F32);
    let mut state = lfm.new_state().unwrap();
    block_on(lfm.forward(&mut state, &[1, 2, 3], 0)).unwrap();
    assert!(!lfm.truncate_state(&mut state, 1));
    assert_eq!(state.len(), 3);
    lfm.reset_state(&mut state);
    assert!(state.is_empty());

    // The context length is enforced.
    let mut small = model.new_state_with_capacity(2).unwrap();
    assert!(block_on(model.forward(&mut small, &[1, 2, 3], 0)).is_err());
}

fn generate(session: &mut Session<CpuBackend>, messages: &[ChatMessage]) -> GenerationOutput {
    let options = GenerateOptions {
        max_new_tokens: 6,
        ..GenerateOptions::default()
    };
    block_on(session.generate(messages, options, |_| {})).unwrap()
}

#[test]
fn sessions_reuse_the_cached_prefix() {
    for source in [llama_checkpoint(), lfm2_checkpoint()] {
        let options = LoadOptions {
            weight_format: WeightFormat::F32,
            context_length: Some(256),
            ..LoadOptions::default()
        };
        let model = Rc::new(block_on(LanguageModel::load(&source, CpuBackend, &options)).unwrap());
        assert!(model.is_stop_token(257));

        let mut session = Session::new(Rc::clone(&model)).unwrap();
        let first = vec![ChatMessage::user("Hi")];
        let answer = generate(&mut session, &first);
        assert_eq!(answer.stats.reused_tokens, 0);
        assert!(answer.stats.generated_tokens > 0);

        // Second turn: the first turn's prompt is served from the cache.
        let mut second = first.clone();
        second.push(ChatMessage::assistant(answer.text.clone()));
        second.push(ChatMessage::user("More"));
        let cached = generate(&mut session, &second);
        let first_prompt = model.render_chat(&first, &serde_json::Map::new()).unwrap();
        let first_len = model.tokenizer.encode(&first_prompt, false).unwrap().len();
        if model.model.has_recurrent_state() {
            // Random weights may emit bytes that do not survive a decode and
            // re-encode round trip; convolution states then start over.
            assert!(cached.stats.reused_tokens >= first_len || cached.stats.reused_tokens == 0);
        } else {
            assert!(
                cached.stats.reused_tokens >= first_len,
                "{:?}",
                cached.stats
            );
        }

        // Same answer as a fresh session.
        let mut fresh = Session::new(Rc::clone(&model)).unwrap();
        let expected = generate(&mut fresh, &second);
        assert_eq!(cached.tokens, expected.tokens);
        assert_eq!(cached.text, expected.text);
    }
}

#[test]
fn continuing_a_cached_sequence_needs_no_rewind() {
    for source in [llama_checkpoint(), lfm2_checkpoint()] {
        let options = LoadOptions {
            weight_format: WeightFormat::F32,
            context_length: Some(256),
            ..LoadOptions::default()
        };
        let model = Rc::new(block_on(LanguageModel::load(&source, CpuBackend, &options)).unwrap());
        let run = |session: &mut Session<CpuBackend>, ids: Vec<u32>| {
            let options = GenerateOptions {
                max_new_tokens: 4,
                ignore_stop_tokens: true,
                ..GenerateOptions::default()
            };
            let mut generation = session.tokens(ids, options).unwrap();
            let mut tokens = Vec::new();
            while let Some(step) = block_on(generation.next()).unwrap() {
                tokens.push(step.token);
            }
            (tokens, generation.stats())
        };
        let mut session = Session::new(Rc::clone(&model)).unwrap();
        run(&mut session, vec![10, 20, 30]);
        // The cache holds the prompt and all but the last sampled token.
        assert_eq!(session.state().len(), 3 + 3);
        let mut next = session.state().tokens().to_vec();
        next.extend([40, 50]);
        let (cached, stats) = run(&mut session, next.clone());
        assert_eq!(stats.reused_tokens, 6);

        let mut fresh = Session::new(Rc::clone(&model)).unwrap();
        let (expected, stats) = run(&mut fresh, next);
        assert_eq!(stats.reused_tokens, 0);
        assert_eq!(cached, expected);
    }
}

#[test]
fn stop_strings_end_generation() {
    let model = Rc::new(
        block_on(LanguageModel::load(
            &llama_checkpoint(),
            CpuBackend,
            &LoadOptions {
                weight_format: WeightFormat::F32,
                context_length: Some(256),
                ..LoadOptions::default()
            },
        ))
        .unwrap(),
    );
    let mut session = Session::new(Rc::clone(&model)).unwrap();
    let messages = [ChatMessage::user("Hello")];
    let plain = GenerateOptions {
        max_new_tokens: 8,
        ignore_stop_tokens: true,
        ..GenerateOptions::default()
    };
    let full = block_on(session.generate(&messages, plain.clone(), |_| {})).unwrap();
    assert_eq!(full.tokens.len(), 8);
    assert_eq!(full.finish, Some(FinishReason::MaxTokens));
    // Stop on the third character of the free-running output, if printable.
    let chars: Vec<char> = full.text.chars().collect();
    if chars.len() >= 4 {
        let stop: String = chars[2..4].iter().collect();
        let mut streamed = String::new();
        let out = block_on(session.generate(
            &messages,
            GenerateOptions {
                stop: vec![stop.clone()],
                ..plain
            },
            |t| streamed.push_str(t),
        ))
        .unwrap();
        assert_eq!(out.finish, Some(FinishReason::StopString));
        assert!(!out.text.contains(&stop));
        assert_eq!(streamed, out.text);
        assert!(full.text.starts_with(&out.text));
    }
}

#[test]
fn generation_stops_when_the_context_is_full() {
    let options = LoadOptions {
        weight_format: WeightFormat::F32,
        context_length: Some(8),
        ..LoadOptions::default()
    };
    let model = Rc::new(
        block_on(LanguageModel::load(
            &llama_checkpoint(),
            CpuBackend,
            &options,
        ))
        .unwrap(),
    );
    let mut session = Session::new(Rc::clone(&model)).unwrap();
    let options = GenerateOptions {
        max_new_tokens: 100,
        ignore_stop_tokens: true,
        ..GenerateOptions::default()
    };
    let mut generation = session
        .tokens(vec![1, 2, 3, 4, 5], options.clone())
        .unwrap();
    let mut steps = 0;
    while block_on(generation.next()).unwrap().is_some() {
        steps += 1;
    }
    // 5 prompt positions + 3 decoded positions fill the 8 slots; the token
    // sampled from the last one cannot be fed.
    assert_eq!(steps, 4);
    assert_eq!(generation.finish_reason(), Some(FinishReason::ContextFull));

    // A prompt longer than the context is refused without running.
    let mut generation = session.tokens(vec![1; 9], options).unwrap();
    assert!(block_on(generation.next()).unwrap().is_none());
    assert_eq!(generation.finish_reason(), Some(FinishReason::ContextFull));
}

pub(crate) fn load_lm(source: &FilesSource, options: LoadOptions) -> Rc<LanguageModel<CpuBackend>> {
    Rc::new(block_on(LanguageModel::load(source, CpuBackend, &options)).unwrap())
}

fn f32_options() -> LoadOptions {
    LoadOptions {
        weight_format: WeightFormat::F32,
        context_length: Some(64),
        ..LoadOptions::default()
    }
}

#[test]
fn score_then_step_matches_one_longer_score() {
    for source in [llama_checkpoint(), lfm2_checkpoint()] {
        let lm = load_lm(&source, f32_options());
        let layers = lm.model.layers().len();
        let all = ForwardOptions {
            logits: Logits::All,
            hidden_states: vec![layers, 0, 1],
        };
        let ids = [3u32, 14, 15, 92, 65];

        let mut one = Session::new(Rc::clone(&lm)).unwrap();
        let full = block_on(one.score(&ids, &all)).unwrap();
        let logits = full.logits.as_ref().unwrap();
        assert_eq!(logits.len(), ids.len() * VOCAB);
        // Hidden states come back in the requested order, every position.
        let indices: Vec<usize> = full.hidden_states.iter().map(|(i, _)| *i).collect();
        assert_eq!(indices, [layers, 0, 1]);
        assert!(
            full.hidden_states
                .iter()
                .all(|(_, h)| h.len() == ids.len() * HIDDEN)
        );

        let mut two = Session::new(Rc::clone(&lm)).unwrap();
        let head = block_on(two.score(&ids[..4], &all)).unwrap();
        let tail = block_on(two.step(ids[4], &all)).unwrap();
        assert_eq!(two.len(), 5);
        let head_logits = head.logits.unwrap();
        assert!(max_diff(&head_logits, &logits[..4 * VOCAB]) < 1e-4);
        assert!(max_diff(&tail.logits.unwrap(), &logits[4 * VOCAB..]) < 1e-4);
        for ((_, a), (_, b)) in tail.hidden_states.iter().zip(&full.hidden_states) {
            assert!(max_diff(a, &b[4 * HIDDEN..]) < 1e-4);
        }

        // Index 0 is the embedding output: rows of the embedding matrix.
        let embedding = &full.hidden_states[1].1;
        let mut fresh = Session::new(Rc::clone(&lm)).unwrap();
        let embed_only = block_on(fresh.score(
            &ids,
            &ForwardOptions {
                logits: Logits::None,
                hidden_states: vec![0],
            },
        ))
        .unwrap();
        assert!(embed_only.logits.is_none());
        assert_eq!(&embed_only.hidden_states[0].1, embedding);

        // The default returns the last position only, identical to `All`'s last row.
        let mut last = Session::new(Rc::clone(&lm)).unwrap();
        let out = block_on(last.score(&ids, &ForwardOptions::default())).unwrap();
        assert_eq!(out.logits.unwrap(), logits[4 * VOCAB..]);

        // Out-of-range hidden state indices are refused.
        let bad = ForwardOptions {
            logits: Logits::Last,
            hidden_states: vec![layers + 1],
        };
        assert!(block_on(last.score(&[1], &bad)).is_err());
    }
}

#[test]
fn session_truncate_and_reset() {
    let lm = load_lm(&llama_checkpoint(), f32_options());
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let opts = ForwardOptions::default();
    let a = block_on(session.score(&[1, 2, 3], &opts)).unwrap();
    session.truncate(2).unwrap();
    assert_eq!(session.state().tokens(), [1, 2]);
    let b = block_on(session.step(3, &opts)).unwrap();
    assert!(max_diff(a.logits.as_ref().unwrap(), b.logits.as_ref().unwrap()) < 1e-5);
    session.reset();
    assert!(session.is_empty());

    let lfm = load_lm(&lfm2_checkpoint(), f32_options());
    let mut session = Session::new(lfm).unwrap();
    block_on(session.score(&[1, 2, 3], &opts)).unwrap();
    assert!(session.truncate(3).is_ok());
    assert!(session.truncate(1).is_err());
    assert_eq!(session.len(), 3);
}

/// Adds `delta` to one weight matrix; fails in `finish` if it never ran.
struct AddToWeight {
    name: &'static str,
    delta: f32,
    applied: std::cell::Cell<bool>,
}

impl webslm_core::TensorTransform for AddToWeight {
    fn applies_to(&self, name: &str) -> bool {
        name == self.name
    }

    fn apply(
        &self,
        _name: &str,
        _rows: usize,
        _cols: usize,
        values: &mut [f32],
    ) -> webslm_core::Result<()> {
        values.iter_mut().for_each(|v| *v += self.delta);
        self.applied.set(true);
        Ok(())
    }

    fn finish(&self) -> webslm_core::Result<()> {
        if self.applied.get() {
            Ok(())
        } else {
            Err(webslm_core::Error::MissingTensor {
                name: self.name.to_owned(),
            })
        }
    }
}

#[test]
fn transforms_edit_weights_before_quantization() {
    let target = "model.layers.1.mlp.down_proj.weight";
    let source = llama_checkpoint();

    // Reference: the same edit baked into the checkpoint file.
    let mut edited = source.clone();
    let file = &source.0["model.safetensors"];
    let header = webslm_core::SafetensorsHeader::parse(file).unwrap();
    let range = header.absolute_range(target).unwrap();
    let mut bytes = file.clone();
    for chunk in bytes[range.start as usize..range.end as usize]
        .as_chunks_mut::<4>()
        .0
    {
        *chunk = (f32::from_le_bytes(*chunk) + 0.01).to_le_bytes();
    }
    edited.insert("model.safetensors", bytes);

    let ids = [7u32, 8, 9];
    let run = |source: &FilesSource, options: LoadOptions| {
        let lm = load_lm(source, options);
        let mut session = Session::new(lm).unwrap();
        block_on(session.score(&ids, &ForwardOptions::default()))
            .unwrap()
            .logits
            .unwrap()
    };
    for format in [WeightFormat::F32, WeightFormat::Q8_0] {
        let options = LoadOptions {
            weight_format: format,
            ..f32_options()
        };
        let transform = Rc::new(AddToWeight {
            name: target,
            delta: 0.01,
            applied: std::cell::Cell::new(false),
        });
        let with_transform = run(
            &source,
            LoadOptions {
                transform: Some(transform),
                ..options.clone()
            },
        );
        let baked = run(&edited, options.clone());
        let base = run(&source, options);
        assert_eq!(with_transform, baked, "{format}");
        assert!(
            max_diff(&with_transform, &base) > 1e-4,
            "{format}: the edit had no effect"
        );
    }

    // A transform that matches nothing fails the load.
    let unmatched = Rc::new(AddToWeight {
        name: "model.layers.9.mlp.down_proj.weight",
        delta: 1.0,
        applied: std::cell::Cell::new(false),
    });
    let options = LoadOptions {
        transform: Some(unmatched),
        ..f32_options()
    };
    assert!(block_on(LanguageModel::load(&source, CpuBackend, &options)).is_err());
}

#[test]
fn loaded_files_are_recorded() {
    let lm = load_lm(&llama_checkpoint(), f32_options());
    let find = |name: &str| lm.files.iter().find(|f| f.file == name).cloned();
    let config = find("config.json").unwrap();
    let bytes = &llama_checkpoint().0["config.json"];
    assert_eq!(config.sha256, Some(webslm_core::source::sha256_hex(bytes)));
    assert!(find("tokenizer.json").unwrap().sha256.is_some());
    // Weights are read by ranges: no hash yet, and the unused `mtp.*`
    // tensor is never read.
    let weights = find("model.safetensors").unwrap();
    assert_eq!(weights.sha256, None);
    let total = llama_checkpoint().0["model.safetensors"].len() as u64;
    assert!(weights.bytes_read < total);
    assert!(find("chat_template.jinja").is_none());
}

#[test]
fn dispatches_on_model_type() {
    let config = ModelConfig::from_json(r#"{"model_type": "qwen3"}"#).unwrap();
    assert_eq!(
        Architecture::from_config(&config),
        Some(Architecture::Qwen3)
    );
    assert_eq!(
        Architecture::from_model_type("idefics3"),
        Some(Architecture::SmolVlm)
    );
    assert_eq!(
        Architecture::from_model_type("qwen2"),
        Some(Architecture::Qwen2)
    );
    assert_eq!(Architecture::from_model_type("gpt2"), None);
}

#[test]
fn only_vlms_take_images() {
    let vlms: Vec<_> = Architecture::ALL
        .iter()
        .filter(|a| a.is_vision_language())
        .collect();
    assert_eq!(vlms, [&Architecture::SmolVlm]);
}

#[test]
fn unsupported_models_are_rejected() {
    let mut source = llama_checkpoint();
    source.insert("config.json", json!({"model_type": "gpt2"}).to_string());
    let err = block_on(LanguageModel::load(
        &source,
        CpuBackend,
        &LoadOptions::default(),
    ))
    .err()
    .unwrap();
    assert!(
        matches!(
            err,
            ModelError::UnsupportedArchitecture(_) | ModelError::Core(_)
        ),
        "{err}"
    );
}

#[test]
fn supported_model_types_are_implemented() {
    for model_type in supported_model_types() {
        let architecture = Architecture::from_model_type(model_type).unwrap();
        assert!(architecture.is_implemented(), "{model_type}");
    }
    // Every implemented architecture is reachable from the list.
    for architecture in Architecture::ALL {
        let listed = supported_model_types()
            .iter()
            .any(|t| Architecture::from_model_type(t) == Some(*architecture));
        assert_eq!(listed, architecture.is_implemented(), "{architecture:?}");
    }
    assert!(!supported_model_types().contains(&"idefics3"));
}

/// Logits of a whole prefill plus decode steps, as raw bits.
pub(crate) fn forward_bits(model: &TextModel<CpuBackend>) -> Vec<u32> {
    let tokens = [5u32, 77, 200, 13, 42, 9, 101, 3, 250, 17];
    let mut state = model.new_state().unwrap();
    let mut out = block_on(model.forward(&mut state, &tokens[..6], 0)).unwrap();
    for (i, &t) in tokens.iter().enumerate().skip(6) {
        out.extend(block_on(model.forward(&mut state, &[t], i)).unwrap());
    }
    out.iter().map(|v| v.to_bits()).collect()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn outputs_do_not_depend_on_the_thread_count() {
    for source in [llama_checkpoint(), lfm2_checkpoint()] {
        for format in [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_0] {
            // Models hold `Rc`s, so each pool loads its own copy.
            let run = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| forward_bits(&load_text(&source, format)))
            };
            let single = run(1);
            for threads in [2, 3, 8] {
                assert_eq!(run(threads), single, "{format}, {threads} threads");
            }
        }
    }
}
