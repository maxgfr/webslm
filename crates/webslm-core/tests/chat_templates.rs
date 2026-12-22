//! Chat templates against `transformers`' `apply_chat_template`.
//!
//! `fixtures/golden/chat_templates.json` (written by
//! `scripts/fixtures/make_chat_fixtures.py`) holds, for every curated model,
//! multi-turn conversations (a system prompt, a follow-up that needs an
//! earlier turn, assistant turns holding reasoning blocks, odd spacing)
//! rendered with and without the generation prompt, thinking on and off
//! for the reasoning models, with their token ids. Each case is rendered
//! with webslm's template engine and tokenizer from the checkpoint's files
//! in `fixtures/cache/` (no weights are read); a model whose files are
//! missing is skipped with a message.
//!
//! The text must equal `apply_chat_template`'s and the ids the checkpoint's
//! `tokenizer.json` run by `tokenizers`. transformers 5 rebuilds some
//! tokenizer pipelines from the tokenizer class instead of reading them from
//! `tokenizer.json` (SmolLM2's `GPT2Tokenizer` splits "\n\n" before a digit
//! into two tokens where the file keeps one, as transformers 4 did); those
//! cases also hold `transformers_ids`.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Map, Value};
use webslm_core::{ChatMessage, ChatTemplate, RenderOptions, Tokenizer};

#[derive(Deserialize)]
struct Fixture {
    conversations: Map<String, Value>,
    models: Map<String, Value>,
}

#[derive(Deserialize)]
struct ModelCases {
    dir: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    conversation: String,
    messages: usize,
    add_generation_prompt: bool,
    template_kwargs: Map<String, Value>,
    text: String,
    ids: Vec<u32>,
    /// What transformers 5 encodes when it differs from tokenizer.json.
    #[serde(default)]
    transformers_ids: Option<Vec<u32>>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_optional(dir: &Path, file: &str) -> Option<Vec<u8>> {
    fs::read(dir.join(file)).ok()
}

fn json(bytes: Option<Vec<u8>>) -> Option<Value> {
    bytes.map(|b| serde_json::from_slice(&b).expect("valid JSON"))
}

#[test]
fn templates_match_transformers() {
    let path = root().join("fixtures/golden/chat_templates.json");
    let fixture: Fixture =
        serde_json::from_slice(&fs::read(&path).expect("chat_templates.json")).unwrap();
    let (mut checked, mut transformers_differ) = (0, 0);
    for (model, cases) in fixture.models {
        let cases: ModelCases = serde_json::from_value(cases).unwrap();
        let dir = root().join("fixtures/cache").join(&cases.dir);
        let Some(tokenizer_json) = read_optional(&dir, "tokenizer.json") else {
            eprintln!("{model}: skipped, {} is missing", dir.display());
            continue;
        };
        let tokenizer = Tokenizer::from_bytes(&tokenizer_json).unwrap();
        let jinja = read_optional(&dir, "chat_template.jinja")
            .map(|b| String::from_utf8(b).expect("UTF-8 template"));
        let template = ChatTemplate::from_checkpoint_files(
            jinja.as_deref(),
            json(read_optional(&dir, "tokenizer_config.json")).as_ref(),
            json(read_optional(&dir, "chat_template.json")).as_ref(),
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{model} has a chat template"));
        for case in &cases.cases {
            let conversation: Vec<ChatMessage> =
                serde_json::from_value(fixture.conversations[&case.conversation].clone()).unwrap();
            let messages = &conversation[..case.messages];
            let options = RenderOptions {
                add_generation_prompt: case.add_generation_prompt,
                kwargs: case.template_kwargs.clone(),
                now_unix_secs: None,
            };
            let label = format!(
                "{model} {} ({} messages, generation prompt {}, {:?})",
                case.conversation, case.messages, case.add_generation_prompt, case.template_kwargs
            );
            let text = template.render(messages, &options).unwrap();
            assert_eq!(text, case.text, "{label}: rendered text");
            let ids = tokenizer.encode(&text, false).unwrap();
            assert_eq!(ids, case.ids, "{label}: token ids");
            checked += 1;
            transformers_differ += usize::from(case.transformers_ids.is_some());
        }
        // Far from the limit on a template's work, whatever the model.
        let long: Vec<ChatMessage> = (0..2_000)
            .map(|i| {
                let text = format!("message {i}: {}", "0123456789abcde ".repeat(32));
                match i % 2 {
                    0 => ChatMessage::user(text),
                    _ => ChatMessage::assistant(text),
                }
            })
            .collect();
        let text = template.render(&long, &RenderOptions::default()).unwrap();
        assert!(text.contains("message 0:") && text.contains("message 1999:"));
        eprintln!("{model}: {} cases identical", cases.cases.len());
    }
    eprintln!(
        "{checked} template cases: text identical to transformers, ids identical to tokenizer.json \
         ({transformers_differ} where transformers 5 tokenizes differently)"
    );
}
