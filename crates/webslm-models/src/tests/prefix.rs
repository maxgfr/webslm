//! The persistent prefix cache on the tiny synthetic checkpoints: a
//! llama-like model, LFM2 (short convolutions), LFM3 (convolutions and a
//! sliding-window ring) and Qwen3.5 (Gated DeltaNet).

use serde_json::Map;
use webslm_ops::{Backend, KvCacheOptions, KvDtype};

use super::*;
use crate::prefix_cache::{MemoryStore, PrefixCache, PrefixStore, encode, fingerprint};

fn options(kv_cache: KvCacheOptions) -> LoadOptions {
    LoadOptions {
        weight_format: WeightFormat::F32,
        context_length: Some(256),
        kv_cache,
        ..LoadOptions::default()
    }
}

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11 + seed) % 250).collect()
}

/// Greedy tokens and the bits of their log-probabilities.
fn run<B: Backend>(
    lm: &Rc<LanguageModel<B>>,
    cache: Option<&PrefixCache>,
    prompt: &[u32],
    marks: &[usize],
) -> (Vec<(u32, u32)>, GenerationStats) {
    let mut session = Session::new(Rc::clone(lm)).unwrap();
    session.set_prefix_cache(cache.cloned());
    let options = GenerateOptions {
        max_new_tokens: 12,
        ignore_stop_tokens: true,
        logprobs: Some(0),
        ..GenerateOptions::default()
    };
    let mut generation = session.tokens(prompt.to_vec(), options).unwrap();
    generation.cache_prefix_at(marks);
    let mut out = Vec::new();
    while let Some(step) = block_on(generation.next()).unwrap() {
        out.push((step.token, step.logprob.unwrap().to_bits()));
    }
    (out, generation.stats())
}

fn int8() -> KvCacheOptions {
    KvCacheOptions {
        dtype: KvDtype::Int8,
        residual: 32,
    }
}

fn int4() -> KvCacheOptions {
    KvCacheOptions {
        dtype: KvDtype::Int4,
        residual: 32,
    }
}

#[test]
fn cache_hits_generate_bit_identical_tokens() {
    for source in all_checkpoints() {
        for kv in [KvCacheOptions::default(), int8(), int4()] {
            let lm = load_lm(&source, options(kv));
            let store = Rc::new(MemoryStore::new(1 << 30));
            let cache = PrefixCache::new(
                Rc::clone(&store) as Rc<dyn PrefixStore>,
                lm.prefix_fingerprint(&["tiny"]),
            )
            .with_units(16, 16);
            let long = prompt(150, 0);
            let (baseline, stats) = run(&lm, None, &long, &[]);
            assert_eq!(stats.restored_tokens, 0);

            // Cold: stores units at 96 (a mark) and 144 (end of the prompt).
            let (cold, stats) = run(&lm, Some(&cache), &long, &[100]);
            if kv.dtype == KvDtype::F32 {
                assert_eq!(cold, baseline, "{kv:?}: storing changed the output");
            } else {
                // A quantized pass quantizes groups before its own queries
                // attend, so where the prefill stops (here, at the units it
                // stores) changes the bits, as prefilling in pieces does.
                assert_eq!(cold.len(), baseline.len());
            }
            assert_eq!(stats.restored_tokens, 0);
            assert_eq!(cache.stats().stored, 2);
            assert_eq!(store.stats().entries, 2);

            // Warm: loads the longest unit and generates the same bits.
            let (warm, stats) = run(&lm, Some(&cache), &long, &[100]);
            assert_eq!(warm, cold, "{kv:?}: a cache hit changed the output");
            assert_eq!(stats.restored_tokens, 144);
            assert_eq!(stats.reused_tokens, 144);
            assert_eq!(cache.stats().hits, 1);

            // Another prompt sharing the first 100 tokens loads the unit at
            // 96, then stores its own end.
            let mut other = long[..100].to_vec();
            other.extend(prompt(60, 5));
            let (expected, _) = run(&lm, None, &other, &[]);
            let (got, stats) = run(&lm, Some(&cache), &other, &[]);
            if kv.dtype == KvDtype::F32 {
                assert_eq!(got, expected, "{kv:?}: a shorter hit changed the output");
            }
            assert_eq!(stats.restored_tokens, 96);
            // Its warm run is identical to its cold one.
            let (again, stats) = run(&lm, Some(&cache), &other, &[]);
            assert_eq!(again, got, "{kv:?}: a second hit changed the output");
            assert_eq!(stats.restored_tokens, 144);

            // A prompt that diverges before the first unit misses.
            let (_, stats) = run(&lm, Some(&cache), &prompt(150, 9), &[]);
            assert_eq!(stats.restored_tokens, 0);
        }
    }
}

#[test]
fn corrupt_and_foreign_entries_fall_back_to_recomputing() {
    for source in all_checkpoints() {
        let lm = load_lm(&source, options(KvCacheOptions::default()));
        let store = Rc::new(MemoryStore::new(1 << 30));
        let fp = lm.prefix_fingerprint(&["tiny"]);
        let cache =
            PrefixCache::new(Rc::clone(&store) as Rc<dyn PrefixStore>, fp).with_units(16, 16);
        let long = prompt(150, 1);
        let (baseline, _) = run(&lm, None, &long, &[]);
        run(&lm, Some(&cache), &long, &[]);
        let key = cache.key(&long[..144]);
        let entry = store.read(&key).unwrap();

        // A flipped byte: rejected, dropped, recomputed.
        let mut bad = entry.as_ref().clone();
        let middle = bad.len() / 2;
        bad[middle] ^= 1;
        store.write(&key, bad);
        let (got, stats) = run(&lm, Some(&cache), &long, &[]);
        assert_eq!(got, baseline);
        assert_eq!(stats.restored_tokens, 0);
        assert_eq!(cache.stats().rejected, 1);
        // Stored again on the way.
        assert!(store.has(&key));

        // An entry of another format version or model under the key.
        let mut old = entry.as_ref().clone();
        old[8] ^= 0xff;
        store.write(&key, old);
        let (got, stats) = run(&lm, Some(&cache), &long, &[]);
        assert_eq!(got, baseline);
        assert_eq!(stats.restored_tokens, 0);
        assert_eq!(cache.stats().rejected, 2);

        // A model loaded differently (int8 KV) has another fingerprint:
        // the f32 entries are never looked at.
        let other = load_lm(&source, options(int8()));
        assert_ne!(other.prefix_fingerprint(&["tiny"]), fp);
        assert_ne!(lm.prefix_fingerprint(&["tiny", "rev2"]), fp);
        let foreign = PrefixCache::new(
            Rc::clone(&store) as Rc<dyn PrefixStore>,
            other.prefix_fingerprint(&["tiny"]),
        )
        .with_units(16, 16);
        let (_, stats) = run(&other, Some(&foreign), &long, &[]);
        assert_eq!(stats.restored_tokens, 0);

        // An entry decoded with the right fingerprint but for another
        // model's layers is refused by the import.
        let snapshot = crate::prefix_cache::decode(&fp, &entry).unwrap();
        assert!(other.model.import_state(&snapshot, 256).is_err());
        let mut short = snapshot.clone();
        short.layers.pop();
        assert!(lm.model.import_state(&short, 256).is_err());
        assert!(lm.model.import_state(&snapshot, 100).is_err());
        assert!(lm.model.import_state(&snapshot, 256).is_ok());
        assert_ne!(fingerprint(&["a"]), fp);
    }
}

#[test]
fn chat_sessions_store_the_system_prompt() {
    let lm = load_lm(&llama_checkpoint(), options(KvCacheOptions::default()));
    let store = Rc::new(MemoryStore::new(1 << 30));
    let cache = PrefixCache::new(
        Rc::clone(&store) as Rc<dyn PrefixStore>,
        lm.prefix_fingerprint(&["tiny"]),
    )
    .with_units(8, 8);
    let system = ChatMessage::system("You are a helpful assistant. ".repeat(4));
    let chat = |question: &str| {
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        session.set_prefix_cache(Some(cache.clone()));
        let messages = [system.clone(), ChatMessage::user(question)];
        let options = GenerateOptions {
            max_new_tokens: 4,
            ignore_stop_tokens: true,
            ..GenerateOptions::default()
        };
        let mut generation = session.chat(&messages, options).unwrap();
        let mut ids = Vec::new();
        while let Some(step) = block_on(generation.next()).unwrap() {
            ids.push(step.token);
        }
        (ids, generation.stats())
    };
    let (_, first) = chat("What is the capital of France?");
    assert_eq!(first.restored_tokens, 0);
    assert_eq!(first.generated_tokens, 4);
    // Another question after the same system prompt starts from it.
    let (_, second) = chat("How far is the Moon?");
    let marks = {
        let messages = [system.clone(), ChatMessage::user("How far is the Moon?")];
        let text = lm.render_chat(&messages, &Map::new()).unwrap();
        let ids = lm.tokenizer.encode(&text, false).unwrap();
        lm.prefix_marks(&messages, &Map::new(), &ids)
    };
    let system_len = marks[0];
    assert!(system_len > 8, "{marks:?}");
    assert_eq!(second.restored_tokens, system_len / 8 * 8);
}

/// The same on the GPU, whose convolution histories and Gated DeltaNet
/// states alternate between two buffers: a hit generates the bits of the
/// run that stored the prefix, for every architecture, from states
/// exported out of either buffer. Skipped without a GPU adapter.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_cache_hits_generate_bit_identical_tokens() {
    let gpu = match block_on(webslm_gpu::GpuBackend::new()) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("SKIPPED: no GPU ({e})");
            return;
        }
    };
    // f32, int8 and int4 KV caches (the quantized ones hold quantized
    // groups at 96 and 144 positions with a residual of 32).
    for kv in [KvCacheOptions::default(), int8(), int4()] {
        for source in all_checkpoints() {
            let lm =
                Rc::new(block_on(LanguageModel::load(&source, gpu.clone(), &options(kv))).unwrap());
            let store = Rc::new(MemoryStore::new(1 << 30));
            let cache = PrefixCache::new(
                Rc::clone(&store) as Rc<dyn PrefixStore>,
                lm.prefix_fingerprint(&["tiny"]),
            )
            .with_units(16, 16);
            // The cold run stores the unit at 96 after one pass over the
            // prompt (odd: the history and the DeltaNet state sit in their
            // second buffer) and the one at 144 after two (even).
            let long = prompt(150, 3);
            let (cold, stats) = run(&lm, Some(&cache), &long, &[100]);
            assert_eq!(stats.restored_tokens, 0);
            assert_eq!(cache.stats().stored, 2, "{kv:?}");
            let (warm, stats) = run(&lm, Some(&cache), &long, &[100]);
            assert_eq!(warm, cold, "{kv:?}: a GPU cache hit changed the output");
            assert_eq!(stats.restored_tokens, 144);
            // Another prompt sharing the first 100 tokens loads the unit at 96.
            let mut other = prompt(150, 3)[..100].to_vec();
            other.extend(prompt(57, 8));
            let (got, stats) = run(&lm, Some(&cache), &other, &[]);
            assert_eq!(stats.restored_tokens, 96);
            let (again, stats) = run(&lm, Some(&cache), &other, &[]);
            assert_eq!(again, got, "{kv:?}: a second GPU hit changed the output");
            assert_eq!(stats.restored_tokens, 144);
        }
    }
}

#[test]
fn a_state_larger_than_the_store_is_not_exported() {
    for source in all_checkpoints() {
        for kv_cache in [KvCacheOptions::default(), int8(), int4()] {
            let lm = load_lm(&source, options(kv_cache));
            let mut state = lm.model.new_state().unwrap();
            block_on(lm.model.forward(&mut state, &prompt(200, 0), 0)).unwrap();
            let snapshot = block_on(lm.model.export_state(&state)).unwrap();
            let size = encode(&[0; 32], &snapshot).len() as u64;
            let least = lm.model.least_exported_bytes(&state);
            assert!(least > size / 4 && least <= size, "{least} of {size}");

            // A store it fits in holds it; one that could never is not
            // handed the entry.
            let save = |max_bytes| {
                let store = Rc::new(MemoryStore::new(max_bytes));
                let cache = PrefixCache::new(store, [0; 32]);
                let held = block_on(cache.save(&lm.model, &state));
                (held, cache.stats().stored)
            };
            assert_eq!(save(size), (true, 1));
            assert_eq!(save(least - 1), (false, 0));
        }
    }
}
