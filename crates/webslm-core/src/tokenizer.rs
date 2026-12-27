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
    /// How vocabulary strings map back to bytes (see
    /// [`Tokenizer::token_bytes`]).
    pieces: PieceEncoding,
}

/// How a vocabulary entry spells its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PieceEncoding {
    /// GPT-2 byte-level BPE: every byte is one printable character.
    ByteLevel,
    /// SentencePiece style: `▁` for spaces, `<0xAB>` byte-fallback tokens.
    Metaspace,
    /// Anything else: tokens are decoded one by one.
    Other,
}

impl PieceEncoding {
    /// Reads the `decoder` section of `tokenizer.json`.
    fn detect(json: &[u8]) -> Self {
        let Ok(value) = serde_json::from_slice::<Value>(json) else {
            return Self::Other;
        };
        fn types(decoder: &Value, out: &mut Vec<String>) {
            if let Some(t) = decoder.get("type").and_then(Value::as_str) {
                out.push(t.to_owned());
            }
            if let Some(list) = decoder.get("decoders").and_then(Value::as_array) {
                for d in list {
                    types(d, out);
                }
            }
        }
        let mut found = Vec::new();
        if let Some(decoder) = value.get("decoder") {
            types(decoder, &mut found);
        }
        if found.iter().any(|t| t == "ByteLevel") {
            Self::ByteLevel
        } else if found
            .iter()
            .any(|t| t == "Metaspace" || t == "ByteFallback" || t == "Replace")
        {
            Self::Metaspace
        } else {
            Self::Other
        }
    }
}

/// The inverse of GPT-2's byte-to-unicode table: printable bytes stand for
/// themselves, the others for code points from U+0100 in byte order.
fn byte_level_byte(c: char) -> Option<u8> {
    let code = c as u32;
    let printable =
        (33..=126).contains(&code) || (161..=172).contains(&code) || (174..=255).contains(&code);
    match code {
        _ if printable => Some(code as u8),
        // The 68 other bytes: 0..=32, 127..=160 and 173, in order.
        256..=288 => Some((code - 256) as u8),
        289..=322 => Some((code - 289 + 127) as u8),
        323 => Some(173),
        _ => None,
    }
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
    /// Loads a tokenizer from the bytes of a `tokenizer.json` file. Its
    /// `truncation` and `padding` settings are ignored, as `transformers`
    /// does unless a call asks for them ([`Tokenizer::with_truncation`] cuts
    /// encodings): they are left over from training, and a corrupt one
    /// (a stride not below the length) panics in the `tokenizers` crate.
    pub fn from_bytes(json: &[u8]) -> Result<Self> {
        let mut inner = tokenizers::Tokenizer::from_bytes(json).map_err(tokenizer_error)?;
        inner.with_padding(None);
        inner.with_truncation(None).map_err(tokenizer_error)?;
        Ok(Self {
            inner,
            pieces: PieceEncoding::detect(json),
        })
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

    /// The same tokenizer with encodings cut to `max_length` tokens, special
    /// tokens included (`None`: never cut), and no padding. This is what
    /// `transformers` tokenizers do with `truncation=True, max_length=...`
    /// and what encoders (sentence embeddings) need.
    pub fn with_truncation(&self, max_length: Option<usize>) -> Result<Self> {
        let mut inner = self.inner.clone();
        inner.with_padding(None);
        inner
            .with_truncation(max_length.map(|max_length| tokenizers::TruncationParams {
                max_length,
                ..Default::default()
            }))
            .map_err(tokenizer_error)?;
        Ok(Self {
            inner,
            pieces: self.pieces,
        })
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

    /// The bytes token `id` adds to the decoded text, or `None` for special
    /// tokens (end of sequence, chat markers...), which decode to nothing.
    /// Byte-level tokens may hold part of a multi-byte UTF-8 character.
    /// Used by constrained decoding, which checks candidate tokens byte by
    /// byte.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let added = self.inner.get_added_tokens_decoder();
        self.piece_bytes(id, added.get(&id))
    }

    fn piece_bytes(&self, id: u32, added: Option<&tokenizers::AddedToken>) -> Option<Vec<u8>> {
        if let Some(added) = added {
            return (!added.special).then(|| added.content.clone().into_bytes());
        }
        let piece = self.inner.id_to_token(id)?;
        match self.pieces {
            PieceEncoding::ByteLevel => {
                if let Some(bytes) = piece
                    .chars()
                    .map(byte_level_byte)
                    .collect::<Option<Vec<u8>>>()
                {
                    return Some(bytes);
                }
            }
            PieceEncoding::Metaspace => {
                if let Some(hex) = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>'))
                    && hex.len() == 2
                    && let Ok(byte) = u8::from_str_radix(hex, 16)
                {
                    return Some(vec![byte]);
                }
                return Some(piece.replace('\u{2581}', " ").into_bytes());
            }
            PieceEncoding::Other => {}
        }
        self.inner.decode(&[id], false).ok().map(String::into_bytes)
    }

    /// [`Tokenizer::token_bytes`] of every id, `0..vocab_size()`.
    pub fn vocabulary_bytes(&self) -> Vec<Option<Vec<u8>>> {
        self.token_bytes_up_to(self.vocab_size())
    }

    /// [`Tokenizer::token_bytes`] of the ids `0..len`: a vocabulary with
    /// gaps has ids past [`Tokenizer::vocab_size`].
    pub fn token_bytes_up_to(&self, len: usize) -> Vec<Option<Vec<u8>>> {
        let added = self.inner.get_added_tokens_decoder();
        (0..len as u32)
            .map(|id| self.piece_bytes(id, added.get(&id)))
            .collect()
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
    held_chars: usize,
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

    /// Complete characters held back with the incomplete one they precede (a
    /// token may be a space and the first byte of a character).
    pub fn held_chars(&self) -> usize {
        self.held_chars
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
            self.held_chars = 0;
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
            let held = full.get(prefix.len()..).unwrap_or_default();
            self.held_chars = held.trim_end_matches(REPLACEMENT).chars().count();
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
    fn truncation_replaces_the_file_settings() {
        // A BERT-style file that pads every text to 8 tokens and cuts at 8,
        // with `[CLS] ... [SEP]` added around each text.
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": {"max_length": 8, "strategy": "LongestFirst", "stride": 0},
            "padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null,
                "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"},
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": {"type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
                "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
                    "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}}},
            "decoder": null,
            "model": {"type": "WordLevel", "unk_token": "[UNK]",
                "vocab": {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "a": 4, "b": 5}}
        });
        let tokenizer = Tokenizer::from_bytes(json.to_string().as_bytes()).unwrap();
        // Neither padded to 8 nor cut at 8, as `transformers` calls it.
        assert_eq!(tokenizer.encode("a b", true).unwrap(), [1, 4, 5, 2]);
        assert_eq!(
            tokenizer.encode("a b a b a b a b a b", true).unwrap().len(),
            12
        );
        let free = tokenizer.with_truncation(None).unwrap();
        assert_eq!(free.encode("a b", true).unwrap(), [1, 4, 5, 2]);
        assert_eq!(free.encode("a b a b a b a b a b", true).unwrap().len(), 12);
        // Cut to 5 tokens, the markers kept.
        let cut = tokenizer.with_truncation(Some(5)).unwrap();
        assert_eq!(cut.encode("a b a b a b", true).unwrap(), [1, 4, 5, 4, 2]);
        assert_eq!(cut.encode("a", true).unwrap(), [1, 4, 2]);
    }

    #[test]
    fn corrupt_truncation_and_padding_settings_are_ignored() {
        let file = |truncation: Value, padding: Value| {
            serde_json::json!({
                "version": "1.0", "truncation": truncation, "padding": padding,
                "added_tokens": [], "normalizer": null,
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "post_processor": null, "decoder": null,
                "model": {"type": "WordLevel", "unk_token": "[UNK]",
                    "vocab": {"[UNK]": 0, "a": 1, "b": 2}}
            })
            .to_string()
        };
        // A stride of the length or more panics in `tokenizers`.
        for (max_length, stride) in [(2, 5), (2, 2), (0, 0), (1, 1)] {
            let truncation = serde_json::json!({"direction": "Right", "max_length": max_length,
                "strategy": "LongestFirst", "stride": stride});
            let tokenizer =
                Tokenizer::from_bytes(file(truncation, Value::Null).as_bytes()).unwrap();
            assert_eq!(tokenizer.encode("a b a b", true).unwrap(), [1, 2, 1, 2]);
        }
        // This many ids would be allocated for every text.
        let padding = serde_json::json!({"strategy": {"Fixed": 2_000_000}, "direction": "Right",
            "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"});
        let tokenizer = Tokenizer::from_bytes(file(Value::Null, padding).as_bytes()).unwrap();
        assert_eq!(tokenizer.encode("a", true).unwrap(), [1]);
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
    fn token_bytes_undo_the_byte_level_table() {
        let tok = byte_level_tokenizer();
        for b in 0u32..256 {
            assert_eq!(tok.token_bytes(b), Some(vec![b as u8]), "byte {b}");
        }
        // Special tokens add no text.
        assert_eq!(tok.token_bytes(256), None);
        assert_eq!(tok.vocabulary_bytes().len(), 257);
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
