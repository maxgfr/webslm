//! Int8 and int4 KV caches and KV eviction on the tiny synthetic
//! checkpoints.

use webslm_ops::{Backend, KvCacheOptions, KvDtype};

use super::*;
use crate::blocks::LayerState;
use crate::eviction::{KvEviction, KvScorer};

fn options(kv_cache: KvCacheOptions, kv_eviction: Option<KvEviction>) -> LoadOptions {
    LoadOptions {
        weight_format: WeightFormat::F32,
        context_length: Some(256),
        kv_cache,
        kv_eviction,
        ..LoadOptions::default()
    }
}

/// Int8 with no residual window, so that most positions are quantized.
fn int8() -> KvCacheOptions {
    KvCacheOptions {
        dtype: KvDtype::Int8,
        residual: 0,
    }
}

/// Int4 with no residual window.
fn int4() -> KvCacheOptions {
    KvCacheOptions {
        dtype: KvDtype::Int4,
        residual: 0,
    }
}

fn policy() -> KvEviction {
    KvEviction {
        budget: 32,
        sinks: 2,
        recent: 8,
        step: 8,
        scorer: KvScorer::KeyDiff,
    }
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % 250).collect()
}

fn all_logits() -> ForwardOptions {
    ForwardOptions {
        logits: Logits::All,
        hidden_states: Vec::new(),
    }
}

/// Logits of every position of `ids` on a fresh state.
fn score(lm: &LanguageModel<CpuBackend>, ids: &[u32]) -> (Vec<f32>, State<CpuBackend>) {
    let mut state = lm.model.new_state().unwrap();
    let out = block_on(lm.model.forward_with(&mut state, ids, 0, &all_logits())).unwrap();
    (out.logits.unwrap(), state)
}

#[test]
fn quantized_kv_caches_stay_close_to_f32() {
    let ids = tokens(100);
    for (source, kv) in all_checkpoints()
        .into_iter()
        .flat_map(|s| [(s.clone(), int8()), (s, int4())])
    {
        let exact = load_lm(&source, options(KvCacheOptions::default(), None));
        let quantized = load_lm(&source, options(kv, None));
        assert_eq!(quantized.model.kv_cache_options().dtype, kv.dtype);
        let (expected, exact_state) = score(&exact, &ids);
        let (got, state) = score(&quantized, &ids);
        // The first group is exact until it is quantized; the rest within a
        // small margin of the f32 logits.
        let diff = max_diff(&got, &expected);
        let scale = expected.iter().fold(0f32, |m, x| m.max(x.abs()));
        let margin = if kv.dtype == KvDtype::Int4 { 0.3 } else { 0.1 };
        eprintln!(
            "{} KV: logits within {diff} of f32 (up to {scale})",
            kv.dtype
        );
        assert!(diff < margin * scale, "{diff} vs logits up to {scale}");
        assert_ne!(got, expected);
        // Decoding on top of the quantized prefill stays close to one pass
        // (a pass quantizes groups before its own queries attend).
        let mut decoded = quantized.model.new_state().unwrap();
        block_on(quantized.model.forward(&mut decoded, &ids[..70], 0)).unwrap();
        let mut last = Vec::new();
        for (i, &id) in ids.iter().enumerate().skip(70) {
            last = block_on(quantized.model.forward(&mut decoded, &[id], i)).unwrap();
        }
        let vocab = quantized.model.vocab_size();
        assert!(max_diff(&last, &got[99 * vocab..]) < margin * scale);
        // Smaller than the f32 caches, once something is quantized.
        let full = exact.model.state_kv_bytes(&exact_state).unwrap();
        let small = quantized.model.state_kv_bytes(&state).unwrap();
        if quantized.model.layers().iter().any(|l| match l.mixer() {
            Mixer::Attention(attn) => attn.sliding_window().is_none(),
            _ => false,
        }) {
            assert!(small * 2 < full, "{small} vs {full}");
        }
        // Rewinding into the quantized positions and copying work.
        assert!(quantized.model.truncate_state(&mut decoded, 40));
        let copy = quantized.model.copy_state(&decoded).unwrap();
        assert_eq!(copy.len(), 40);
    }
}

#[test]
fn a_long_continuation_does_not_change_the_scores_of_the_next() {
    let prefix = tokens(63);
    let long = tokens(40);
    let short = vec![7, 8, 9];
    for kv_cache in [int8(), int4()] {
        let lm = load_lm(&llama_checkpoint(), options(kv_cache, None));
        let score = |continuations: &[Vec<u32>]| {
            let mut session = Session::new(Rc::clone(&lm)).unwrap();
            block_on(session.score_continuations(&prefix, continuations)).unwrap()
        };
        let alone = score(std::slice::from_ref(&short));
        // The long one quantizes positions of the prefix.
        let after = score(&[long.clone(), short.clone()]);
        assert_eq!(after[1], alone[0]);
    }
}

#[test]
fn memory_reports_follow_the_load_options() {
    let lm = load_lm(&llama_checkpoint(), options(int8(), Some(policy())));
    let report = lm.model.memory_report();
    assert_eq!(report.kv_cache, int8());
    assert_eq!(report.kv_budget, Some(32));
    assert_eq!(report.estimate, lm.model.memory_estimate());
    assert_eq!(report.estimate.context_length, 256);
    // Capped by the budget: no growth per position.
    assert_eq!(report.estimate.kv_per_token, 0);
    let plain = load_lm(
        &llama_checkpoint(),
        options(KvCacheOptions::default(), None),
    );
    assert!(plain.model.memory_estimate().kv_cache > report.estimate.kv_cache);
}

#[test]
fn eviction_keeps_the_cache_within_the_budget() {
    let ids = tokens(100);
    for source in all_checkpoints() {
        let full = load_lm(&source, options(KvCacheOptions::default(), None));
        for kv_cache in [KvCacheOptions::default(), int8(), int4()] {
            let lm = load_lm(&source, options(kv_cache, Some(policy())));
            let evicts = lm.model.evicting().is_some();
            let (logits, mut state) = score(&lm, &ids);
            assert_eq!(state.len(), 100);
            let vocab = lm.model.vocab_size();
            assert_eq!(logits.len(), 100 * vocab);
            assert!(logits.iter().all(|x| x.is_finite()));
            if !evicts {
                // Every attention layer slides (none here): nothing to do.
                continue;
            }
            assert!(state.kv_rows() <= 32, "{} rows", state.kv_rows());
            assert!(state.evicted() >= 68);
            for (layer, layer_state) in lm.model.layers().iter().zip(state.layer_states()) {
                if let (Mixer::Attention(attn), LayerState::Attention(cache)) =
                    (layer.mixer(), layer_state)
                    && attn.sliding_window().is_none()
                {
                    assert_eq!(lm.model.backend().kv_len(cache), state.kv_rows());
                }
            }
            // Until the budget is first reached, nothing changes.
            if kv_cache == KvCacheOptions::default() {
                let (expected, _) = score(&full, &ids);
                assert!(max_diff(&logits[..32 * vocab], &expected[..32 * vocab]) < 1e-4);
            }
            // Deterministic.
            let (again, _) = score(&lm, &ids);
            assert_eq!(again, logits);
            // Rewinding after the last eviction keeps the state (models
            // with recurrent layers recompute, which a budget may refuse)...
            let len = state.len();
            if !lm.model.has_recurrent_state() {
                assert!(lm.model.truncate_state(&mut state, len - 2));
                assert_eq!(state.len(), len - 2);
                let next =
                    block_on(lm.model.forward(&mut state, &ids[len - 2..], len - 2)).unwrap();
                assert!(max_diff(&next, &logits[(len - 1) * vocab..]) < 1e-4);
            }
            // ...rewinding before it cannot, and says so.
            assert!(!lm.model.truncate_state(&mut state, 3));
            assert!(state.is_empty());
            // The synchronous pass refuses to go past the budget.
            let mut state = lm.model.new_state().unwrap();
            assert!(lm.model.forward_tensor(&mut state, &ids[..40], 0).is_err());
        }
    }
}

#[test]
fn generation_stays_coherent_past_the_budget() {
    let source = llama_checkpoint();
    let full = load_lm(&source, options(KvCacheOptions::default(), None));
    let lm = load_lm(&source, options(KvCacheOptions::default(), Some(policy())));
    let run = |lm: &Rc<LanguageModel<CpuBackend>>, prompt: Vec<u32>, max: usize| {
        let mut session = Session::new(Rc::clone(lm)).unwrap();
        let options = GenerateOptions {
            max_new_tokens: max,
            ignore_stop_tokens: true,
            ..GenerateOptions::default()
        };
        let mut generation = session.tokens(prompt, options).unwrap();
        let mut ids = Vec::new();
        while let Some(step) = block_on(generation.next()).unwrap() {
            ids.push(step.token);
        }
        (ids, session.state().kv_rows(), session.state().len())
    };
    // A short prompt and answer fit the budget: same tokens as without
    // eviction.
    let (expected, _, _) = run(&full, tokens(10), 15);
    let (got, rows, _) = run(&lm, tokens(10), 15);
    assert_eq!(got, expected);
    assert!(rows <= 32);
    // A long prompt (prefilled in pieces) and a long answer: generation
    // goes on past the budget, the caches stay within it.
    let (ids, rows, len) = run(&lm, tokens(90), 60);
    assert_eq!(ids.len(), 60);
    assert!(rows <= 32 && len >= 149, "{rows} rows, {len} positions");

    // Scoring continuations restores the evicted state from a copy.
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let prefix = tokens(60);
    let continuations = vec![vec![1, 2, 3], vec![4], vec![5, 6]];
    let scores = block_on(session.score_continuations(&prefix, &continuations)).unwrap();
    let again = block_on(session.score_continuations(&prefix, &continuations)).unwrap();
    assert_eq!(scores.len(), 3);
    for (a, b) in scores.iter().zip(&again) {
        assert!(max_diff(a, b) < 1e-4, "{a:?} {b:?}");
    }
    assert_eq!(session.state().tokens(), prefix);
    assert!(session.state().evicted() > 0);
}
