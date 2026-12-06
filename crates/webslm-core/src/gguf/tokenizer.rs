//! A `tokenizer.json` built from a GGUF file's `tokenizer.ggml.*` metadata.
//!
//! - `gpt2` vocabularies (byte-level BPE: SmolLM2, Qwen, LFM2, Llama 3...)
//!   become a byte-level BPE with the vocabulary and merges of the file and
//!   the pre-tokenizer of the original `tokenizer.json`, chosen by
//!   `tokenizer.ggml.pre` (the name llama.cpp's converter gives each
//!   pre-tokenizer: `smollm`, `qwen2`, `qwen35`, `llama-bpe`, `lfm2`,
//!   `gpt-2`...);
//! - `llama` vocabularies (SentencePiece BPE: Llama 2, Mistral 7B...) become
//!   a BPE with byte fallback whose merges are derived from the vocabulary
//!   scores, as `transformers` converts them (`LlamaConverter`).
//!
//! Tokens of type control (3) are special added tokens, user-defined ones
//! (4) plain added tokens. Other vocabularies (`bert`, `t5`...) are refused:
//! a `tokenizer.json` next to the GGUF file is used instead (see
//! [`super::GgufSource`]).

// The vocabulary keys and pre-tokenizer names follow llama.cpp
// (gguf-py/gguf/constants.py, src/llama-vocab.cpp), licensed under MIT; the
// SentencePiece merge order follows transformers' `SentencePieceExtractor`
// (Apache-2.0). See THIRD_PARTY.md.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use super::GgufFile;
use crate::error::{Error, Result};

/// `tokenizer.ggml.token_type` of special tokens.
const CONTROL: i64 = 3;
/// `tokenizer.ggml.token_type` of added tokens.
const USER_DEFINED: i64 = 4;
/// `tokenizer.ggml.token_type` of unused slots.
const UNUSED: i64 = 5;

/// Llama 3's pre-tokenizer pattern (three digits at a time).
const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen2 / Qwen3's pattern (one digit at a time).
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen3.5's pattern (marks join letters).
const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn strings(file: &GgufFile, key: &str) -> Option<Vec<String>> {
    file.get_array(key)?
        .iter()
        .map(|v| v.as_str().map(str::to_owned))
        .collect()
}

fn missing(key: &str) -> Error {
    Error::Tokenizer(format!("the GGUF file has no `{key}`"))
}

/// Normalizer and pre-tokenizer of a byte-level BPE, by `tokenizer.ggml.pre`.
fn byte_level_pipeline(pre: &str) -> (Value, Value) {
    let byte_level = |use_regex: bool| json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": use_regex});
    let split = |pattern: &str| json!({"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false});
    let sequence = |items: Vec<Value>| json!({"type": "Sequence", "pretokenizers": items});
    match pre {
        "smollm" | "codeshell" | "exaone" | "minerva" => (
            Value::Null,
            sequence(vec![
                json!({"type": "Digits", "individual_digits": true}),
                byte_level(true),
            ]),
        ),
        "modern-bert" => (json!({"type": "NFC"}), byte_level(true)),
        "qwen2" | "deepseek-r1-qwen" | "hunyuan" => (
            json!({"type": "NFC"}),
            sequence(vec![split(QWEN2_PATTERN), byte_level(false)]),
        ),
        "qwen35" => (
            json!({"type": "NFC"}),
            sequence(vec![split(QWEN35_PATTERN), byte_level(false)]),
        ),
        "llama-bpe" | "llama3" | "lfm2" | "smaug-bpe" | "falcon3" | "pixtral" => (
            Value::Null,
            sequence(vec![split(LLAMA3_PATTERN), byte_level(false)]),
        ),
        // `gpt-2`, `default` and names without a known pattern: GPT-2's.
        _ => (Value::Null, byte_level(true)),
    }
}

/// Bos/eos prepended and appended when the file asks for them.
fn post_processor(file: &GgufFile, tokens: &[String], default_bos: bool) -> Value {
    let id = |key: &str| file.get_u64(&format!("tokenizer.ggml.{key}_token_id"));
    let flag = |key: &str, default: bool| {
        file.get_bool(&format!("tokenizer.ggml.add_{key}_token"))
            .unwrap_or(default)
    };
    let mut specials = Map::new();
    let mut piece = |key: &str, add: bool| -> Option<Value> {
        let id = id(key).filter(|_| add)?;
        let token = tokens.get(id as usize)?.clone();
        specials.insert(
            token.clone(),
            json!({"id": token, "ids": [id], "tokens": [token]}),
        );
        Some(json!({"SpecialToken": {"id": token, "type_id": 0}}))
    };
    let bos = piece("bos", flag("bos", default_bos));
    let eos = piece("eos", flag("eos", false));
    if bos.is_none() && eos.is_none() {
        return Value::Null;
    }
    let sequence = |name: &str, type_id: u32| json!({"Sequence": {"id": name, "type_id": type_id}});
    let single: Vec<Value> = bos
        .iter()
        .cloned()
        .chain([sequence("A", 0)])
        .chain(eos.iter().cloned())
        .collect();
    let pair: Vec<Value> = single
        .iter()
        .cloned()
        .chain(bos.iter().cloned())
        .chain([sequence("B", 1)])
        .chain(eos.iter().cloned())
        .collect();
    json!({"type": "TemplateProcessing", "single": single, "pair": pair, "special_tokens": specials})
}

/// Control and user-defined tokens as `added_tokens` entries.
fn added_tokens(tokens: &[String], types: &[i64]) -> Vec<Value> {
    tokens
        .iter()
        .zip(types)
        .enumerate()
        .filter(|(_, (_, t))| matches!(**t, CONTROL | USER_DEFINED))
        .map(|(id, (content, kind))| {
            json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": *kind == CONTROL,
            })
        })
        .collect()
}

fn vocab(tokens: &[String], types: &[i64]) -> Map<String, Value> {
    let mut vocab = Map::new();
    for (id, token) in tokens.iter().enumerate() {
        // Unused slots may repeat a placeholder: keep the first id.
        if types.get(id) == Some(&UNUSED) && vocab.contains_key(token) {
            continue;
        }
        vocab.entry(token.clone()).or_insert_with(|| id.into());
    }
    vocab
}

/// The `tokenizer.json` document of a GGUF file's vocabulary.
pub fn tokenizer_json(file: &GgufFile) -> Result<Value> {
    let model = file
        .get_str("tokenizer.ggml.model")
        .ok_or_else(|| missing("tokenizer.ggml.model"))?;
    let tokens =
        strings(file, "tokenizer.ggml.tokens").ok_or_else(|| missing("tokenizer.ggml.tokens"))?;
    let types: Vec<i64> = match file.get_array("tokenizer.ggml.token_type") {
        Some(items) => items.iter().map(|v| v.as_i64().unwrap_or(1)).collect(),
        None => vec![1; tokens.len()],
    };
    match model {
        "gpt2" => {
            let merges = strings(file, "tokenizer.ggml.merges")
                .ok_or_else(|| missing("tokenizer.ggml.merges"))?;
            let merges: Vec<Value> = merges
                .iter()
                .map(|m| {
                    let (a, b) = m.split_once(' ').unwrap_or((m, ""));
                    json!([a, b])
                })
                .collect();
            let pre = file.get_str("tokenizer.ggml.pre").unwrap_or("default");
            let (mut normalizer, mut pre_tokenizer) = byte_level_pipeline(pre);
            let mmbert = pre == "mmbert";
            let decoder = if mmbert {
                normalizer = json!({"type":"Replace", "pattern":{"String":" "}, "content":"▁"});
                pre_tokenizer = json!({"type":"Metaspace", "replacement":"▁", "prepend_scheme": file.get_str("tokenizer.ggml.metaspace.prepend_scheme").unwrap_or("always"), "split":true});
                json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]})
            } else {
                json!({"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true})
            };
            let mut added = added_tokens(&tokens, &types);
            if matches!(pre, "modern-bert" | "mmbert") {
                let mask = file.get_u64("tokenizer.ggml.mask_token_id");
                for tok in &mut added {
                    if tok.get("id").and_then(Value::as_u64) == mask {
                        tok["lstrip"] = true.into();
                    }
                }
            }
            let unk = mmbert
                .then(|| {
                    file.get_u64("tokenizer.ggml.unknown_token_id")
                        .and_then(|id| tokens.get(id as usize).cloned())
                })
                .flatten();
            Ok(json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added,
                "normalizer": normalizer,
                "pre_tokenizer": pre_tokenizer,
                "post_processor": post_processor(file, &tokens, false),
                "decoder": decoder,
                "model": {
                    "type": "BPE", "dropout": null, "unk_token": unk,
                    "continuing_subword_prefix": null, "end_of_word_suffix": null,
                    "fuse_unk": mmbert, "byte_fallback": mmbert, "ignore_merges": false,
                    "vocab": vocab(&tokens, &types), "merges": merges,
                },
            }))
        }
        "llama" => {
            let scores: Vec<f64> = match file.get_array("tokenizer.ggml.scores") {
                Some(items) => items.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect(),
                None => vec![0.0; tokens.len()],
            };
            let unk = file
                .get_u64("tokenizer.ggml.unknown_token_id")
                .and_then(|id| tokens.get(id as usize).cloned());
            let prefix_space = file
                .get_bool("tokenizer.ggml.add_space_prefix")
                .unwrap_or(true);
            let mut normalizers = Vec::new();
            if prefix_space {
                normalizers.push(json!({"type": "Prepend", "prepend": "▁"}));
            }
            normalizers
                .push(json!({"type": "Replace", "pattern": {"String": " "}, "content": "▁"}));
            let mut decoders = vec![
                json!({"type": "Replace", "pattern": {"String": "▁"}, "content": " "}),
                json!({"type": "ByteFallback"}),
                json!({"type": "Fuse"}),
            ];
            if prefix_space {
                decoders.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
            }
            Ok(json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added_tokens(&tokens, &types),
                "normalizer": {"type": "Sequence", "normalizers": normalizers},
                "pre_tokenizer": null,
                "post_processor": post_processor(file, &tokens, true),
                "decoder": {"type": "Sequence", "decoders": decoders},
                "model": {
                    "type": "BPE", "dropout": null, "unk_token": unk,
                    "continuing_subword_prefix": null, "end_of_word_suffix": null,
                    "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
                    "vocab": vocab(&tokens, &types),
                    "merges": sentencepiece_merges(&tokens, &types, &scores),
                },
            }))
        }
        other => Err(Error::Tokenizer(format!(
            "GGUF vocabulary `{other}` is not supported: add the model's tokenizer.json next to the GGUF file"
        ))),
    }
}

/// The merges of a SentencePiece BPE vocabulary: every split of a token
/// into two tokens of the vocabulary, the merges producing higher-scored
/// tokens first (transformers' `SentencePieceExtractor.extract`).
fn sentencepiece_merges(tokens: &[String], types: &[i64], scores: &[f64]) -> Vec<Value> {
    let ids: HashMap<&str, usize> = tokens
        .iter()
        .enumerate()
        .rev()
        .map(|(id, t)| (t.as_str(), id))
        .collect();
    let mut by_score: Vec<usize> = (0..tokens.len())
        .filter(|&id| types.get(id).is_none_or(|&t| t == 1))
        .collect();
    by_score.sort_by(|&a, &b| {
        scores
            .get(b)
            .unwrap_or(&0.0)
            .total_cmp(scores.get(a).unwrap_or(&0.0))
    });
    let mut merges: Vec<(f64, &str, &str)> = Vec::new();
    for id in by_score {
        let token = tokens[id].as_str();
        let mut local: Vec<(usize, usize, &str, &str)> = token
            .char_indices()
            .skip(1)
            .filter_map(|(at, _)| {
                let (left, right) = token.split_at(at);
                Some((*ids.get(left)?, *ids.get(right)?, left, right))
            })
            .collect();
        local.sort_by_key(|&(l, r, _, _)| (l, r));
        let score = scores.get(id).copied().unwrap_or(0.0);
        merges.extend(local.into_iter().map(|(_, _, l, r)| (score, l, r)));
    }
    merges.sort_by(|a, b| b.0.total_cmp(&a.0));
    merges.into_iter().map(|(_, l, r)| json!([l, r])).collect()
}

/// [`tokenizer_json`] serialized.
pub fn tokenizer_json_bytes(file: &GgufFile) -> Result<Vec<u8>> {
    serde_json::to_vec(&tokenizer_json(file)?).map_err(|e| Error::Tokenizer(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufValue, GgufWriter};
    use crate::tokenizer::Tokenizer;

    fn s(v: &str) -> GgufValue {
        GgufValue::String(v.to_owned())
    }

    fn array(items: impl IntoIterator<Item = GgufValue>) -> GgufValue {
        GgufValue::Array(items.into_iter().collect())
    }

    #[test]
    fn sentencepiece_vocabulary_encodes_by_score() {
        // <unk> <s> </s> <0x0A>, then pieces; "▁ab" outscores "▁a" + "b".
        let tokens = [
            "<unk>", "<s>", "</s>", "<0x0A>", "▁", "a", "b", "▁a", "ab", "▁ab",
        ];
        let types = [2, 3, 3, 6, 1, 1, 1, 1, 1, 1];
        let scores = [0.0, 0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -0.5];
        let mut w = GgufWriter::new();
        w.metadata("general.architecture", s("llama"))
            .metadata("tokenizer.ggml.model", s("llama"))
            .metadata("tokenizer.ggml.tokens", array(tokens.map(s)))
            .metadata(
                "tokenizer.ggml.token_type",
                array(types.map(GgufValue::I32)),
            )
            .metadata("tokenizer.ggml.scores", array(scores.map(GgufValue::F32)))
            .metadata("tokenizer.ggml.unknown_token_id", GgufValue::U32(0))
            .metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(1))
            .metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(2));
        let file = GgufFile::parse(&w.to_bytes()).unwrap();
        let json = tokenizer_json_bytes(&file).unwrap();
        let tokenizer = Tokenizer::from_bytes(&json).unwrap();
        // Bos added by default; "▁ab" in one piece.
        assert_eq!(tokenizer.encode("ab", true).unwrap(), [1, 9]);
        assert_eq!(tokenizer.encode("ab\n", false).unwrap(), [9, 3]);
        assert_eq!(tokenizer.decode(&[9, 3], false).unwrap(), "ab\n");
        assert_eq!(tokenizer.encode("</s>", false).unwrap(), [2]);
    }

    #[test]
    fn byte_level_vocabulary_with_merges_and_specials() {
        let mut tokens: Vec<String> = (0u8..=255)
            .map(|b| {
                let c = byte_char(b);
                c.to_string()
            })
            .collect();
        tokens.push("Ġh".to_owned());
        tokens.push("Ġhi".to_owned());
        tokens.push("<|im_start|>".to_owned());
        let mut types = vec![GgufValue::I32(1); 258];
        types.push(GgufValue::I32(3));
        let mut w = GgufWriter::new();
        w.metadata("tokenizer.ggml.model", s("gpt2"))
            .metadata("tokenizer.ggml.pre", s("smollm"))
            .metadata("tokenizer.ggml.tokens", array(tokens.iter().map(|t| s(t))))
            .metadata("tokenizer.ggml.token_type", GgufValue::Array(types))
            .metadata("tokenizer.ggml.merges", array([s("Ġ h"), s("Ġh i")]));
        let file = GgufFile::parse(&w.to_bytes()).unwrap();
        let tokenizer = Tokenizer::from_bytes(&tokenizer_json_bytes(&file).unwrap()).unwrap();
        let hi = tokenizer.encode("<|im_start|> hi 12", false).unwrap();
        // Digits split one by one (smollm).
        // Token ids are the bytes in this vocabulary: " " is 32.
        assert_eq!(hi, [258, 257, 32, u32::from(b'1'), u32::from(b'2')]);
        assert_eq!(tokenizer.decode(&hi, false).unwrap(), "<|im_start|> hi 12");
        assert_eq!(tokenizer.decode(&hi, true).unwrap(), " hi 12");
    }

    /// GPT-2's byte-to-unicode map.
    fn byte_char(b: u8) -> char {
        let printable =
            |b: u8| (b'!'..=b'~').contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae;
        if printable(b) {
            return char::from(b);
        }
        let n = (0..b).filter(|&x| !printable(x)).count() as u32;
        char::from_u32(256 + n).unwrap()
    }

    #[test]
    fn unsupported_vocabularies_are_explained() {
        let mut w = GgufWriter::new();
        w.metadata("tokenizer.ggml.model", s("bert"))
            .metadata("tokenizer.ggml.tokens", array([s("[CLS]")]));
        let file = GgufFile::parse(&w.to_bytes()).unwrap();
        assert!(
            tokenizer_json(&file)
                .unwrap_err()
                .to_string()
                .contains("tokenizer.json")
        );
        let empty = GgufFile::parse(&GgufWriter::new().to_bytes()).unwrap();
        assert!(tokenizer_json(&empty).is_err());
    }
}
