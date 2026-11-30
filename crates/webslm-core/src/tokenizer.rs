//! Tokenization with the checkpoint's own `tokenizer.json`.
//!
//! A thin wrapper around the [`tokenizers`] crate built without its C
//! dependencies (regexes go through `fancy-regex`), so the same code runs
//! natively and on `wasm32-unknown-unknown`.
//!
//! [`IncrementalDecoder`] turns a stream of generated ids into text deltas,
//! holding back bytes until they form complete UTF-8 characters (byte-level
//! BPE splits multi-byte characters such as emoji across several tokens).

use serde_json::Value;

use crate::error::{Error, Result};

/// The replacement character the decoder emits for incomplete UTF-8.
const REPLACEMENT: char = '\u{FFFD}';

/// A Hugging Face tokenizer loaded from `tokenizer.json`.
#[derive(Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish_non_exhaustive()
    }
}

fn tokenizer_error(e: impl std::fmt::Display) -> Error {
    Error::Tokenizer(e.to_string())
}

impl Tokenizer {
    /// Loads a tokenizer from the bytes of a `tokenizer.json` file.
    pub fn from_bytes(json: &[u8]) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(json).map_err(tokenizer_error)?;
        Ok(Self { inner })
    }

    /// Encodes `text`. With `add_special_tokens`, the tokenizer's
    /// post-processor adds its markers (for example a BOS token); chat
    /// prompts rendered from a template already contain them and should pass
    /// `false`. Special tokens written in `text` are always recognized.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode_fast(text, add_special_tokens)
            .map_err(tokenizer_error)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decodes ids to text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(tokenizer_error)
    }

    /// Id of a token, special tokens included.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Text of a token id.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Number of ids, added tokens included.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// The wrapped `tokenizers` object.
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }
}

/// Streams generated ids to text, one complete-UTF-8 delta at a time.
///
/// Decoding token by token is wrong for two reasons: a character may span
/// several byte-level tokens, and some decoders (SentencePiece-style
/// metaspace) change the first token's text depending on context. This keeps
/// a small window of already-emitted ids as context (`prefix_offset`) and
/// only emits text once it no longer ends with an incomplete character, the
/// same scheme as `transformers`' `TextStreamer` and `tokenizers`'
/// `DecodeStream`.
#[derive(Debug, Clone, Default)]
pub struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
    skip_special_tokens: bool,
}

impl IncrementalDecoder {
    /// A decoder with no history.
    pub fn new(skip_special_tokens: bool) -> Self {
        Self {
            skip_special_tokens,
            ..Self::default()
        }
    }

    /// Adds `id` and returns the newly completed text (possibly empty).
    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<String> {
        self.ids.push(id);
        let prefix = tokenizer.decode(
            &self.ids[self.prefix_offset..self.read_offset],
            self.skip_special_tokens,
        )?;
        let full = tokenizer.decode(&self.ids[self.prefix_offset..], self.skip_special_tokens)?;
        if full.len() > prefix.len()
            && !full.ends_with(REPLACEMENT)
            && full.is_char_boundary(prefix.len())
        {
            let delta = full[prefix.len()..].to_owned();
            self.prefix_offset = self.read_offset;
            self.read_offset = self.ids.len();
            // Older ids are no longer needed as context.
            if self.prefix_offset > 0 {
                self.ids.drain(..self.prefix_offset);
                self.read_offset -= self.prefix_offset;
                self.prefix_offset = 0;
            }
            Ok(delta)
        } else {
            Ok(String::new())
        }
    }

    /// Returns whatever is still held back (an incomplete character decodes
    /// to U+FFFD) and resets the decoder.
    pub fn flush(&mut self, tokenizer: &Tokenizer) -> Result<String> {
        let prefix = tokenizer.decode(
            &self.ids[self.prefix_offset..self.read_offset],
            self.skip_special_tokens,
        )?;
        let full = tokenizer.decode(&self.ids[self.prefix_offset..], self.skip_special_tokens)?;
        *self = Self::new(self.skip_special_tokens);
        Ok(full.get(prefix.len()..).unwrap_or_default().to_owned())
    }
}

/// Special tokens declared in `tokenizer_config.json`, exposed to chat
/// templates as `bos_token`, `eos_token`, `pad_token` and `unk_token`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecialTokens {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub pad_token: Option<String>,
    pub unk_token: Option<String>,
}

impl SpecialTokens {
    /// Reads the special tokens of a `tokenizer_config.json` document. Each
    /// may be a string or an `AddedToken` object with a `content` field.
    pub fn from_tokenizer_config(json: &Value) -> Self {
        let get = |key: &str| match json.get(key) {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Object(o)) => o.get("content").and_then(Value::as_str).map(str::to_owned),
            _ => None,
        };
        Self {
            bos_token: get("bos_token"),
            eos_token: get("eos_token"),
            pad_token: get("pad_token"),
            unk_token: get("unk_token"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny byte-level BPE tokenizer: single bytes as tokens, no merges.
    fn byte_level_tokenizer() -> Tokenizer {
        let vocab = byte_vocab();
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 256, "content": "<|end|>", "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                "vocab": vocab, "merges": []}
        });
        Tokenizer::from_bytes(serde_json::to_string(&json).unwrap().as_bytes()).unwrap()
    }

    #[test]
    fn split_regex_with_lookahead_is_supported() {
        // The Qwen / LFM2 pre-tokenizer: `Split(Regex, Isolated)` whose
        // pattern needs lookahead (`\s+(?!\S)`), which only the
        // `fancy-regex` engine of the wasm-compatible build provides.
        let mut vocab = byte_vocab();
        vocab.insert("Ġb".to_owned(), serde_json::json!(256));
        let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                "vocab": vocab, "merges": [["Ġ", "b"]]}
        });
        let tok = Tokenizer::from_bytes(serde_json::to_string(&json).unwrap().as_bytes()).unwrap();
        // "a  b" splits into "a", " ", " b": the lookahead leaves the last
        // space attached to "b", where the merge applies.
        assert_eq!(
            tok.encode("a  b", false).unwrap(),
            [u32::from(b'a'), 32, 256]
        );
        assert_eq!(tok.decode(&[97, 32, 256], false).unwrap(), "a  b");
    }

    /// The GPT-2 byte-to-unicode table as a vocabulary: printable bytes map
    /// to themselves, the others to code points from U+0100, id = byte.
    fn byte_vocab() -> serde_json::Map<String, Value> {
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
            vocab.insert(c.to_string(), serde_json::json!(b));
        }
        vocab
    }

    #[test]
    fn encodes_and_decodes_bytes() {
        let tok = byte_level_tokenizer();
        let ids = tok.encode("hé", false).unwrap();
        assert_eq!(ids, [b'h' as u32, 0xc3, 0xa9]);
        assert_eq!(tok.decode(&ids, false).unwrap(), "hé");
        assert_eq!(tok.token_to_id("<|end|>"), Some(256));
        assert_eq!(tok.vocab_size(), 257);
        // Special tokens in the text are matched whole.
        assert_eq!(tok.encode("a<|end|>", false).unwrap(), [b'a' as u32, 256]);
        assert_eq!(tok.decode(&[b'a' as u32, 256], true).unwrap(), "a");
    }

    #[test]
    fn incremental_decoding_waits_for_complete_characters() {
        let tok = byte_level_tokenizer();
        let text = "a🙂b é";
        let ids = tok.encode(text, false).unwrap();
        let mut decoder = IncrementalDecoder::new(true);
        let mut deltas = Vec::new();
        for &id in &ids {
            let delta = decoder.push(&tok, id).unwrap();
            assert!(!delta.contains(REPLACEMENT), "{delta:?}");
            deltas.push(delta);
        }
        deltas.push(decoder.flush(&tok).unwrap());
        assert_eq!(deltas.concat(), text);
        // The emoji's four bytes come out at once, on its last byte.
        assert_eq!(deltas[1..5], ["", "", "", "🙂"]);
    }

    #[test]
    fn flush_returns_incomplete_tail() {
        let tok = byte_level_tokenizer();
        let mut decoder = IncrementalDecoder::new(false);
        assert_eq!(decoder.push(&tok, 0xf0).unwrap(), "");
        assert_eq!(decoder.flush(&tok).unwrap(), REPLACEMENT.to_string());
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(matches!(
            Tokenizer::from_bytes(b"{}"),
            Err(Error::Tokenizer(_))
        ));
    }

    #[test]
    fn special_tokens_from_config() {
        let config = serde_json::json!({
            "bos_token": {"content": "<s>", "lstrip": false},
            "eos_token": "</s>",
            "pad_token": null
        });
        let special = SpecialTokens::from_tokenizer_config(&config);
        assert_eq!(special.bos_token.as_deref(), Some("<s>"));
        assert_eq!(special.eos_token.as_deref(), Some("</s>"));
        assert_eq!(special.pad_token, None);
        assert_eq!(special.unk_token, None);
    }
}
