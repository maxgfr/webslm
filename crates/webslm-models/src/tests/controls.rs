//! Generation controls on the tiny synthetic checkpoints.

use std::sync::Arc;

use webslm_core::sampling::logsumexp;
use webslm_core::{JsonGrammar, SamplingParams};

use super::*;

fn lm(source: &FilesSource, context: usize) -> Rc<LanguageModel<CpuBackend>> {
    load_lm(
        source,
        LoadOptions {
            weight_format: WeightFormat::F32,
            context_length: Some(context),
            ..LoadOptions::default()
        },
    )
}

/// Free-running generation (stop tokens ignored).
fn free(max_new_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_new_tokens,
        ignore_stop_tokens: true,
        ..GenerateOptions::default()
    }
}

/// Every step of a generation over `ids`.
fn steps(session: &mut Session<CpuBackend>, ids: Vec<u32>, options: GenerateOptions) -> Vec<Step> {
    let mut generation = session.tokens(ids, options).unwrap();
    let mut out = Vec::new();
    while let Some(step) = block_on(generation.next()).unwrap() {
        out.push(step);
    }
    out
}

fn tokens_of(steps: &[Step]) -> Vec<u32> {
    steps.iter().map(|s| s.token).collect()
}

const PROMPT: [u32; 5] = [72, 101, 108, 108, 111];

#[test]
fn stop_token_ids_end_generation() {
    let lm = lm(&llama_checkpoint(), 256);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let all = steps(&mut session, PROMPT.to_vec(), free(12));
    let target = all[5].token;
    let first = all.iter().position(|s| s.token == target).unwrap();
    let stopped = steps(
        &mut session,
        PROMPT.to_vec(),
        GenerateOptions {
            stop_tokens: vec![target],
            ..free(12)
        },
    );
    assert_eq!(stopped.len(), first + 1);
    assert_eq!(tokens_of(&stopped), tokens_of(&all[..=first]));
    assert_eq!(
        stopped.last().unwrap().finish,
        Some(FinishReason::StopToken)
    );
}

#[test]
fn partial_stop_strings_are_held_back_then_released() {
    let lm = lm(&llama_checkpoint(), 256);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let all = steps(&mut session, PROMPT.to_vec(), free(10));
    let full: String = all.iter().map(|s| s.text.as_str()).collect();
    let chars: Vec<char> = full.chars().collect();
    assert!(chars.len() >= 4, "{full:?}");
    // A stop string that starts like the output but never completes: its
    // possible start is held back while it could still match, then
    // released at the end.
    let stop: String = chars[1..3].iter().chain(['\u{0}'].iter()).collect();
    let held = steps(
        &mut session,
        PROMPT.to_vec(),
        GenerateOptions {
            stop: vec![stop.clone()],
            ..free(10)
        },
    );
    let text: String = held.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(text, full);
    assert_eq!(held.last().unwrap().finish, Some(FinishReason::MaxTokens));
    // Holding text back does not move the tokens it comes from.
    let offsets = |steps: &[Step]| -> Vec<usize> { steps.iter().map(|s| s.text_offset).collect() };
    assert_eq!(offsets(&held), offsets(&all));
    let texts = all.iter().map(|s| s.text.len());
    let starts: Vec<usize> = texts
        .scan(0, |at, len| Some(std::mem::replace(at, *at + len)))
        .collect();
    assert_eq!(offsets(&all), starts);
    // A stop string spanning several tokens that does occur: nothing of it
    // is emitted, not even its first characters while it was incomplete.
    let stop: String = chars[1..4].iter().collect();
    let cut = steps(
        &mut session,
        PROMPT.to_vec(),
        GenerateOptions {
            stop: vec![stop.clone()],
            ..free(10)
        },
    );
    let text: String = cut.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(text, full[..full.find(&stop).unwrap()]);
    assert_eq!(cut.last().unwrap().finish, Some(FinishReason::StopString));
}

#[test]
fn text_offsets_count_characters() {
    let lm = lm(&llama_checkpoint(), 256);
    let mut session = Session::new(lm).unwrap();
    let mut generation = session.tokens(PROMPT.to_vec(), free(7)).unwrap();
    // One token per byte: "é" is two of them, "日" three.
    generation.force_text("aé日b").unwrap();
    let mut offsets = Vec::new();
    while let Some(step) = block_on(generation.next()).unwrap() {
        offsets.push(step.text_offset);
    }
    assert_eq!(offsets, [0, 1, 1, 2, 2, 2, 3]);
}

#[test]
fn text_offsets_count_the_characters_before_an_incomplete_one() {
    let mut source = llama_checkpoint();
    // The token of "~" becomes a space and the first byte of "é".
    let json = tokenizer_json();
    assert!(json.contains("\"~\":126"));
    source.insert(
        "tokenizer.json",
        json.replace("\"~\":126", "\"\u{120}\u{c3}\":126"),
    );
    let mut session = Session::new(lm(&source, 256)).unwrap();
    let mut generation = session.tokens(PROMPT.to_vec(), free(4)).unwrap();
    generation.force_tokens(&[u32::from(b'a'), 126, 0xa9, u32::from(b'b')]);
    let mut offsets = Vec::new();
    let mut text = String::new();
    while let Some(step) = block_on(generation.next()).unwrap() {
        offsets.push(step.text_offset);
        text.push_str(&step.text);
    }
    assert_eq!(text, "a éb");
    assert_eq!(offsets, [0, 1, 2, 3]);
}

#[test]
fn a_callback_can_stop_generation() {
    let lm = lm(&llama_checkpoint(), 256);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let mut seen = 0;
    let out = block_on(
        session.generate_with(&[ChatMessage::user("Hi")], free(50), |step| {
            seen += 1;
            assert!(step.finish.is_none());
            seen < 3
        }),
    )
    .unwrap();
    assert_eq!(out.tokens.len(), 3);
    assert_eq!(out.finish, Some(FinishReason::Aborted));
    // The cache holds the prompt and the first two tokens: the third was
    // never fed.
    assert_eq!(out.stats.generated_tokens, 3);
}

#[test]
fn seeded_sampling_is_reproducible() {
    for source in all_checkpoints() {
        let lm = lm(&source, 256);
        let sample = |seed: u64| {
            let options = GenerateOptions {
                sampling: SamplingParams {
                    temperature: 1.0,
                    top_p: 0.95,
                    presence_penalty: 0.5,
                    frequency_penalty: 0.2,
                    seed: Some(seed),
                    ..SamplingParams::greedy()
                },
                ..free(24)
            };
            let mut session = Session::new(Rc::clone(&lm)).unwrap();
            tokens_of(&steps(&mut session, PROMPT.to_vec(), options))
        };
        let a = sample(7);
        assert_eq!(a, sample(7));
        assert_ne!(a, sample(8));
    }
}

#[test]
fn log_probabilities_follow_the_logits() {
    let lm = lm(&llama_checkpoint(), 256);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let out = steps(
        &mut session,
        PROMPT.to_vec(),
        GenerateOptions {
            logprobs: Some(3),
            ..free(4)
        },
    );
    // Teacher-forced logits of the same positions.
    let mut reference = Session::new(Rc::clone(&lm)).unwrap();
    let mut ids = PROMPT.to_vec();
    ids.extend(out[..3].iter().map(|s| s.token));
    let all = block_on(reference.score(
        &ids,
        &ForwardOptions {
            logits: Logits::All,
            hidden_states: Vec::new(),
        },
    ))
    .unwrap()
    .logits
    .unwrap();
    for (i, step) in out.iter().enumerate() {
        let row = &all[(PROMPT.len() - 1 + i) * VOCAB..][..VOCAB];
        let expected = row[step.token as usize] - logsumexp(row);
        assert!((step.logprob.unwrap() - expected).abs() < 1e-4);
        assert_eq!(step.top_logprobs.len(), 3);
        // Greedy decoding picks the most likely token.
        assert_eq!(step.top_logprobs[0].token, step.token);
        assert!((step.top_logprobs[0].logprob - expected).abs() < 1e-4);
        assert!(step.top_logprobs[0].logprob >= step.top_logprobs[1].logprob);
    }
    // Off by default.
    let plain = steps(&mut session, PROMPT.to_vec(), free(2));
    assert!(
        plain
            .iter()
            .all(|s| s.logprob.is_none() && s.top_logprobs.is_empty())
    );
}

/// Pushes every logit but one token's down.
struct Only(u32);

impl LogitsProcessor for Only {
    fn process(&mut self, logits: &mut [f32], _generated: &[u32]) -> Result<()> {
        for (i, l) in logits.iter_mut().enumerate() {
            if i as u32 != self.0 {
                *l = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }
}

#[test]
fn processors_forced_tokens_and_loop_detection() {
    let lm = lm(&llama_checkpoint(), 256);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let options = GenerateOptions {
        loop_detection: Some(LoopDetection::default()),
        ..free(100)
    };
    let mut generation = session.tokens(PROMPT.to_vec(), options).unwrap();
    generation.add_logits_processor(Only(b'a' as u32));
    generation.force_text("xy").unwrap();
    let mut out = Vec::new();
    while let Some(step) = block_on(generation.next()).unwrap() {
        out.push(step);
    }
    assert_eq!(out[0].token, b'x' as u32);
    assert!(out[0].forced && out[1].forced && !out[2].forced);
    assert!(out[2..].iter().all(|s| s.token == b'a' as u32));
    // 32 identical tokens make a loop.
    assert_eq!(out.len(), 2 + 32);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Loop));
}

#[test]
fn thinking_budget_forces_the_closing_tag() {
    let lm = lm(&llama_checkpoint(), 256);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let prompt = lm.tokenizer.encode("Q: hi\n<t>", false).unwrap();
    let options = GenerateOptions {
        thinking_budget: Some(ThinkingBudget {
            max_tokens: 4,
            open: "<t>".to_owned(),
            close: "</t>".to_owned(),
        }),
        ..free(12)
    };
    let out = steps(&mut session, prompt, options);
    let text: String = out.iter().map(|s| s.text.as_str()).collect();
    // Four free tokens, then the forced closing tag (four byte tokens with
    // this tokenizer), then free tokens again.
    let forced: Vec<usize> = (0..out.len()).filter(|&i| out[i].forced).collect();
    assert_eq!(forced, [4, 5, 6, 7], "{text:?}");
    let forced_text: Vec<u8> = out[4..8].iter().map(|s| s.token as u8).collect();
    assert_eq!(forced_text, b"</t>");
    assert_eq!(out.len(), 12);
}

/// A GGUF file whose unused slots repeat one placeholder leaves gaps in the
/// vocabulary: fewer tokens than the largest id.
#[test]
fn json_output_uses_the_tokens_after_a_gap_in_the_vocabulary() {
    let mut source = llama_checkpoint();
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&source.0["tokenizer.json"]).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    vocab.retain(|_, id| (32..128).contains(&id.as_u64().unwrap()));
    source.insert("tokenizer.json", tokenizer.to_string());
    let lm = lm(&source, 64);
    assert!(lm.tokenizer.vocab_size() < usize::from(b'{'));
    let options = GenerateOptions {
        json: Some(Arc::new(
            JsonGrammar::from_schema(&serde_json::json!({"const": {}})).unwrap(),
        )),
        ..free(8)
    };
    let out = steps(&mut Session::new(lm).unwrap(), PROMPT.to_vec(), options);
    assert_eq!(tokens_of(&out), [u32::from(b'{'), u32::from(b'}')]);
}

#[test]
fn json_output_follows_the_schema() {
    for source in all_checkpoints() {
        let lm = lm(&source, 512);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"enum": ["yes", "no"]}, "score": {"type": "integer"}},
            "required": ["answer", "score"]
        });
        let grammar = Arc::new(JsonGrammar::from_schema(&schema).unwrap());
        for seed in 0..3 {
            let mut session = Session::new(Rc::clone(&lm)).unwrap();
            let options = GenerateOptions {
                json: Some(Arc::clone(&grammar)),
                sampling: SamplingParams {
                    temperature: 1.0,
                    seed: Some(seed),
                    ..SamplingParams::greedy()
                },
                max_new_tokens: 300,
                ..GenerateOptions::default()
            };
            let out = steps(&mut session, PROMPT.to_vec(), options);
            let text: String = out.iter().map(|s| s.text.as_str()).collect();
            let last = out.last().unwrap();
            if last.finish == Some(FinishReason::Complete) {
                let value: serde_json::Value = serde_json::from_str(&text).unwrap();
                assert!(["yes", "no"].contains(&value["answer"].as_str().unwrap()));
                let score = value["score"].as_f64().unwrap();
                assert_eq!(score.fract(), 0.0, "{text:?}");
            } else {
                // Only a long integer can run out of tokens.
                assert_eq!(last.finish, Some(FinishReason::MaxTokens), "{text:?}");
            }
        }
    }
}

#[test]
fn json_waits_for_the_end_of_a_reasoning_block() {
    let lm = lm(&llama_checkpoint(), 512);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let prompt = lm.tokenizer.encode("<t>", false).unwrap();
    let options = GenerateOptions {
        json: Some(Arc::new(
            JsonGrammar::from_schema(&serde_json::json!({"enum": [true, false]})).unwrap(),
        )),
        thinking_budget: Some(ThinkingBudget {
            max_tokens: 3,
            open: "<t>".to_owned(),
            close: "</t>".to_owned(),
        }),
        ..free(40)
    };
    let out = steps(&mut session, prompt, options);
    let text: String = out.iter().map(|s| s.text.as_str()).collect();
    let close = text.find("</t>").expect("closed block") + 4;
    let answer = text[close..].trim_start();
    assert!(answer == "true" || answer == "false", "{text:?}");
}

#[test]
fn prefill_in_pieces_gives_the_same_tokens() {
    for source in all_checkpoints() {
        let lm = lm(&source, 256);
        let prompt: Vec<u32> = (0..23).map(|i| (i * 37 % 250) as u32).collect();
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let expected = tokens_of(&steps(&mut session, prompt.clone(), free(6)));

        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let mut generation = session.tokens(prompt.clone(), free(6)).unwrap();
        let mut progress = Vec::new();
        loop {
            let (done, total) = block_on(generation.prefill(5)).unwrap();
            assert_eq!(total, 23);
            if progress.last() == Some(&done) {
                break;
            }
            progress.push(done);
        }
        // The last prompt position is left for `next`.
        assert_eq!(progress, [5, 10, 15, 20, 22]);
        let mut got = Vec::new();
        while let Some(step) = block_on(generation.next()).unwrap() {
            got.push(step.token);
        }
        assert_eq!(got, expected);
    }
}

#[test]
fn continuations_share_one_computed_prefix() {
    for source in all_checkpoints() {
        let lm = lm(&source, 64);
        let prefix = [3u32, 14, 15, 92, 65, 35];
        let continuations = vec![vec![89u32, 79, 32], vec![38], vec![46, 26, 43, 38], vec![]];
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let scores = block_on(session.score_continuations(&prefix, &continuations)).unwrap();
        // The prefix ran once; each continuation but its last token after it.
        let expected_computed = prefix.len() + 2 + 3;
        assert_eq!(session.state().computed(), expected_computed);
        assert_eq!(session.state().tokens(), prefix);

        for (continuation, got) in continuations.iter().zip(&scores) {
            assert_eq!(got.len(), continuation.len());
            if continuation.is_empty() {
                continue;
            }
            // Same as scoring prefix + continuation from scratch.
            let mut fresh = Session::new(Rc::clone(&lm)).unwrap();
            let mut ids = prefix.to_vec();
            ids.extend(&continuation[..continuation.len() - 1]);
            let all = block_on(fresh.score(
                &ids,
                &ForwardOptions {
                    logits: Logits::All,
                    hidden_states: Vec::new(),
                },
            ))
            .unwrap()
            .logits
            .unwrap();
            for (i, &token) in continuation.iter().enumerate() {
                let row = &all[(prefix.len() - 1 + i) * VOCAB..][..VOCAB];
                let expected = row[token as usize] - logsumexp(row);
                assert!(
                    (got[i] - expected).abs() < 1e-4,
                    "{i}: {} vs {expected}",
                    got[i]
                );
            }
        }

        // Again with the prefix cached: only its last token runs (models
        // with recurrent layers cannot rewind one position and rerun it all).
        let before = session.state().computed();
        let again = block_on(session.score_continuations(&prefix, &continuations)).unwrap();
        let rerun = if lm.model.has_recurrent_state() {
            prefix.len()
        } else {
            1
        };
        assert_eq!(session.state().computed() - before, rerun + 5);
        assert_eq!(again, scores);
    }
}

#[test]
fn a_snapshot_of_another_model_is_refused() {
    let [a, b] = [(); 2].map(|()| lm(&llama_checkpoint(), 64));
    let mut session = Session::new(Rc::clone(&a)).unwrap();
    block_on(session.score(&PROMPT, &ForwardOptions::default())).unwrap();
    let snapshot = session.snapshot().unwrap();
    // Same dimensions, but its activations are the other model's.
    let mut other = Session::new(b).unwrap();
    assert!(other.restore(&snapshot).is_err());
    assert!(other.is_empty());
    let mut same = Session::new(a).unwrap();
    same.restore(&snapshot).unwrap();
    assert_eq!(same.state().tokens(), PROMPT);
}

#[test]
fn forks_continue_from_the_same_prefix() {
    for source in all_checkpoints() {
        let lm = lm(&source, 64);
        let mut base = Session::new(Rc::clone(&lm)).unwrap();
        block_on(base.score(&PROMPT, &ForwardOptions::default())).unwrap();
        let snapshot = base.snapshot().unwrap();
        let mut fork = base.fork().unwrap();
        assert_eq!(fork.state().tokens(), PROMPT);

        // Each continues independently; the prefix is not recomputed.
        let mut a_ids = PROMPT.to_vec();
        a_ids.push(7);
        let mut b_ids = PROMPT.to_vec();
        b_ids.push(9);
        let a = tokens_of(&steps(&mut base, a_ids.clone(), free(5)));
        let b = tokens_of(&steps(&mut fork, b_ids.clone(), free(5)));
        assert_eq!(fork.state().computed(), PROMPT.len() + 1 + 4);

        let fresh = |ids: Vec<u32>| {
            let mut s = Session::new(Rc::clone(&lm)).unwrap();
            tokens_of(&steps(&mut s, ids, free(5)))
        };
        assert_eq!(a, fresh(a_ids));
        assert_eq!(b, fresh(b_ids.clone()));

        // Restoring a snapshot brings the prefix back.
        base.restore(&snapshot).unwrap();
        assert_eq!(base.state().tokens(), PROMPT);
        assert_eq!(tokens_of(&steps(&mut base, b_ids, free(5))), b);
    }
}

#[test]
fn context_shift_keeps_long_generations_going() {
    for source in all_checkpoints() {
        let lm = lm(&source, 16);
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let options = GenerateOptions {
            context_shift: Some(ContextShift { keep: Some(3) }),
            ..free(40)
        };
        let mut generation = session.tokens(PROMPT.to_vec(), options).unwrap();
        let mut count = 0;
        while block_on(generation.next()).unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, 40);
        assert_eq!(generation.finish_reason(), Some(FinishReason::MaxTokens));
        assert!(generation.stats().dropped_tokens > 0);
        drop(generation);
        assert!(session.len() <= 16);
        assert_eq!(session.state().tokens()[..3], PROMPT[..3]);

        // Without it, the same generation stops at the end of the context.
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let out = steps(&mut session, PROMPT.to_vec(), free(40));
        assert_eq!(out.len(), 16 - PROMPT.len() + 1);
        assert_eq!(out.last().unwrap().finish, None);

        // A prompt longer than the context is cut in the middle.
        let long: Vec<u32> = (0..30).map(|i| i as u32 + 40).collect();
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let mut generation = session
            .tokens(
                long.clone(),
                GenerateOptions {
                    context_shift: Some(ContextShift { keep: Some(2) }),
                    ..free(3)
                },
            )
            .unwrap();
        while block_on(generation.next()).unwrap().is_some() {}
        assert_eq!(generation.finish_reason(), Some(FinishReason::MaxTokens));
        assert_eq!(generation.stats().dropped_tokens, 30 - (2 + 14 / 2));
        drop(generation);
        assert_eq!(session.state().tokens()[..2], long[..2]);
        assert_eq!(session.state().tokens()[2..9], long[23..]);
    }
}

#[test]
fn explicit_context_shift_matches_a_fresh_computation() {
    for source in all_checkpoints() {
        let lm = lm(&source, 64);
        let ids: Vec<u32> = (0..20).map(|i| (i * 11 % 250) as u32).collect();
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        block_on(session.score(&ids, &ForwardOptions::default())).unwrap();
        block_on(session.shift_context(4, 10)).unwrap();
        let mut kept = ids[..4].to_vec();
        kept.extend(&ids[14..]);
        assert_eq!(session.state().tokens(), kept);
        let shifted = block_on(session.step(5, &ForwardOptions::default())).unwrap();

        let mut fresh = Session::new(Rc::clone(&lm)).unwrap();
        kept.push(5);
        let expected = block_on(fresh.score(&kept, &ForwardOptions::default())).unwrap();
        assert!(max_diff(&shifted.logits.unwrap(), &expected.logits.unwrap()) < 1e-4);
    }
}

#[test]
fn a_reasoning_tag_inside_the_document_keeps_the_json_constraint() {
    let lm = lm(&llama_checkpoint(), 512);
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let schema = serde_json::json!({"enum": ["the <think> tag"]});
    let options = GenerateOptions {
        json: Some(Arc::new(JsonGrammar::from_schema(&schema).unwrap())),
        thinking_budget: Some(ThinkingBudget::new(100)),
        ..free(40)
    };
    let out = steps(&mut session, PROMPT.to_vec(), options);
    let text: String = out.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(text, "\"the <think> tag\"");
    assert_eq!(out.last().unwrap().finish, Some(FinishReason::Complete));
}

#[test]
fn the_json_constraint_starts_right_after_a_speculated_reasoning_block() {
    let lm = lm(&llama_checkpoint(), 512);
    let run = |options: GenerateOptions| {
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let mut generation = session.tokens(PROMPT.to_vec(), options)?;
        let mut out = Vec::new();
        while let Some(step) = block_on(generation.next())? {
            out.push(step);
        }
        let accepted = generation.stats().accepted_tokens;
        Ok::<_, ModelError>((tokens_of(&out), accepted))
    };
    // The tiny model repeats itself, so its n-gram drafts are accepted.
    let (text, _) = run(free(12)).unwrap();
    let close: String = text.iter().map(|&t| t as u8 as char).collect();
    let schema = serde_json::json!({"const": {"a": 1}});
    let options = |speculative| GenerateOptions {
        json: Some(Arc::new(JsonGrammar::from_schema(&schema).unwrap())),
        thinking_budget: Some(ThinkingBudget {
            open: "Hello".to_owned(),
            close: close.clone(),
            ..ThinkingBudget::new(100)
        }),
        speculative,
        ..free(40)
    };
    let (plain, _) = run(options(Speculative::Off)).unwrap();
    assert!(plain.len() > text.len());
    let (speculated, accepted) = run(options(Speculative::Draft(5))).unwrap();
    assert!(accepted > 0);
    assert_eq!(speculated, plain);
}
