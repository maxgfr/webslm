//! Chat templates: the checkpoint's own Jinja template, rendered with
//! [`minijinja`].
//!
//! The environment mirrors the one `transformers` uses in
//! `apply_chat_template`, so prompts are byte-identical:
//!
//! - `trim_blocks` and `lstrip_blocks` on, loop controls (`break`/`continue`)
//!   available, Python string and dict methods through `minijinja-contrib`'s
//!   `pycompat` (`.strip()`, `.startswith()`, `.items()`...);
//! - globals `raise_exception(message)` and `strftime_now(format)`;
//! - a `tojson` filter that behaves like Python's `json.dumps` (`", "` and
//!   `": "` separators, no ASCII or HTML escaping, optional `indent`);
//! - the `{% generation %}` block of assistant-mask templates is accepted
//!   and ignored;
//! - the context holds `messages`, `add_generation_prompt`, `tools` and
//!   `documents` (both `none`), the special tokens of `tokenizer_config.json`
//!   and any extra keyword arguments (e.g. `enable_thinking`).

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, Value as JinjaValue, ValueKind};
use minijinja::{Environment, ErrorKind};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::tokenizer::SpecialTokens;

const TEMPLATE_NAME: &str = "chat";

/// One part of a message that mixes text with images or videos (a
/// `transformers` content list: `{"type": "text", "text": ...}`,
/// `{"type": "image"}`, `{"type": "video"}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    /// Text.
    Text(String),
    /// An image: the template renders its placeholder, the processor of
    /// the model replaces it with the image's tokens.
    Image,
    /// A video, likewise.
    Video,
}

/// One message of a conversation.
///
/// Its JSON form is `{"role": ..., "content": ...}`, `content` being a
/// string or a list of parts (`{"type": "text", "text": ...}`,
/// `{"type": "image"}`, `{"type": "video"}`; OpenAI's `image_url` and
/// `input_text` parts are read as images and text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// `"system"`, `"user"`, `"assistant"`...
    pub role: String,
    /// The message text (the text parts joined, when it has parts).
    pub content: String,
    /// The content as parts, in order, when the message holds images or
    /// videos; empty for a plain text message.
    pub parts: Vec<ContentPart>,
}

impl ChatMessage {
    /// A message with the given role.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            parts: Vec::new(),
        }
    }

    /// A message made of parts (text, images, videos), in order.
    pub fn with_parts(role: impl Into<String>, parts: Vec<ContentPart>) -> Self {
        let content = parts
            .iter()
            .filter_map(|p| match p {
                ContentPart::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        Self {
            role: role.into(),
            content,
            parts,
        }
    }

    /// A `system` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// A `user` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// An `assistant` message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// Number of image parts.
    pub fn image_count(&self) -> usize {
        self.parts
            .iter()
            .filter(|p| matches!(p, ContentPart::Image))
            .count()
    }

    /// Number of video parts.
    pub fn video_count(&self) -> usize {
        self.parts
            .iter()
            .filter(|p| matches!(p, ContentPart::Video))
            .count()
    }
}

impl Serialize for ChatMessage {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("role", &self.role)?;
        if self.parts.is_empty() {
            map.serialize_entry("content", &self.content)?;
        } else {
            let parts: Vec<Value> = self
                .parts
                .iter()
                .map(|p| match p {
                    ContentPart::Text(text) => {
                        serde_json::json!({"type": "text", "text": text})
                    }
                    ContentPart::Image => serde_json::json!({"type": "image"}),
                    ContentPart::Video => serde_json::json!({"type": "video"}),
                })
                .collect();
            map.serialize_entry("content", &parts)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for ChatMessage {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        use serde::de::Error as _;
        #[derive(Deserialize)]
        struct Raw {
            role: String,
            #[serde(default)]
            content: Value,
        }
        let raw = Raw::deserialize(deserializer)?;
        match raw.content {
            Value::Null => Ok(Self::new(raw.role, "")),
            Value::String(text) => Ok(Self::new(raw.role, text)),
            Value::Array(items) => {
                let mut parts = Vec::with_capacity(items.len());
                for item in &items {
                    parts.push(parse_part(item).map_err(D::Error::custom)?);
                }
                // Text-only lists stay plain messages.
                if parts.iter().all(|p| matches!(p, ContentPart::Text(_))) {
                    let message = Self::with_parts(raw.role, parts);
                    return Ok(Self::new(message.role, message.content));
                }
                Ok(Self::with_parts(raw.role, parts))
            }
            other => Err(D::Error::custom(format!(
                "message content must be a string or a list of parts, got {other}"
            ))),
        }
    }
}

/// One element of a content list.
fn parse_part(item: &Value) -> std::result::Result<ContentPart, String> {
    let text = || {
        ContentPart::Text(
            item.get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        )
    };
    match item.get("type").and_then(Value::as_str) {
        Some("text" | "input_text") => Ok(text()),
        Some("image" | "image_url" | "input_image") => Ok(ContentPart::Image),
        Some("video" | "video_url") => Ok(ContentPart::Video),
        Some(other) => Err(format!("unsupported content part type `{other}`")),
        None if item.get("text").is_some() => Ok(text()),
        None => Err(format!("content part without a type: {item}")),
    }
}

/// Options of [`ChatTemplate::render`].
#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    /// Append the header of a new assistant turn.
    pub add_generation_prompt: bool,
    /// Extra variables, e.g. `{"enable_thinking": false}`. They override the
    /// special tokens but not `messages` or `add_generation_prompt`.
    pub kwargs: Map<String, Value>,
    /// Current time for `strftime_now`, in seconds since the Unix epoch
    /// (UTC). `None` reads the system clock where there is one; on
    /// `wasm32-unknown-unknown` the host must provide it.
    pub now_unix_secs: Option<i64>,
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    special: SpecialTokens,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("special", &self.special)
            .finish_non_exhaustive()
    }
}

/// Work one rendering may do, in minijinja's fuel: one unit per instruction
/// and per 64 bytes of text produced or read by a filter. A template is code
/// from the checkpoint: nested loops would otherwise not end, and repeated
/// text would exhaust memory. A megabyte of conversation in 2,000 messages
/// takes a few percent of it.
const MAX_FUEL: u64 = 10_000_000;

fn template_error(e: &minijinja::Error) -> Error {
    // The alternate form includes the template line that failed.
    Error::Template(format!("{e:#}"))
}

impl ChatTemplate {
    /// Compiles a template.
    pub fn new(source: &str, special: SpecialTokens) -> Result<Self> {
        let mut env = Environment::new();
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| template_error(&e))?;
        env.set_syntax(syntax);
        env.set_fuel(Some(MAX_FUEL));
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_filter("tojson", tojson);
        env.add_template_owned(TEMPLATE_NAME, strip_generation_tags(source))
            .map_err(|e| template_error(&e))?;
        Ok(Self { env, special })
    }

    /// Picks the template of a checkpoint the way `transformers` does:
    /// `chat_template.jinja` first, then `chat_template` in
    /// `tokenizer_config.json` (a string, or a list of named templates of
    /// which `default` is used), then `chat_template.json`. Returns `None`
    /// when the checkpoint has no template (base models).
    pub fn from_checkpoint_files(
        chat_template_jinja: Option<&str>,
        tokenizer_config: Option<&Value>,
        chat_template_json: Option<&Value>,
    ) -> Result<Option<Self>> {
        let special = tokenizer_config
            .map(SpecialTokens::from_tokenizer_config)
            .unwrap_or_default();
        let source = match chat_template_jinja {
            Some(source) => Some(source.to_owned()),
            None => tokenizer_config
                .and_then(|c| c.get("chat_template"))
                .or_else(|| chat_template_json.and_then(|c| c.get("chat_template")))
                .map(select_template)
                .transpose()?,
        };
        source.map(|s| Self::new(&s, special)).transpose()
    }

    /// The special tokens passed to the template.
    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.special
    }

    /// Renders a conversation into a prompt string.
    pub fn render(&self, messages: &[ChatMessage], options: &RenderOptions) -> Result<String> {
        let mut ctx = Map::new();
        let special = [
            ("bos_token", &self.special.bos_token),
            ("eos_token", &self.special.eos_token),
            ("pad_token", &self.special.pad_token),
            ("unk_token", &self.special.unk_token),
        ];
        for (key, value) in special {
            if let Some(token) = value {
                ctx.insert(key.to_owned(), Value::String(token.clone()));
            }
        }
        ctx.extend(options.kwargs.clone());
        let messages =
            serde_json::to_value(messages).map_err(|e| Error::Template(e.to_string()))?;
        ctx.insert("messages".to_owned(), messages);
        ctx.insert("tools".to_owned(), Value::Null);
        ctx.insert("documents".to_owned(), Value::Null);
        ctx.insert(
            "add_generation_prompt".to_owned(),
            Value::Bool(options.add_generation_prompt),
        );

        let now = options.now_unix_secs.unwrap_or_else(system_now);
        let strftime_now = JinjaValue::from_function(move |format: String| strftime(&format, now));
        let ctx = minijinja::context! {
            strftime_now => strftime_now,
            ..JinjaValue::from(Serde(&ctx))
        };

        let template = self
            .env
            .get_template(TEMPLATE_NAME)
            .map_err(|e| template_error(&e))?;
        template.render(ctx).map_err(|e| template_error(&e))
    }
}

/// Picks the source out of a `chat_template` value: a string, or a list of
/// `{name, template}` objects.
fn select_template(value: &Value) -> Result<String> {
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::Array(items) => {
            let named = |name: &str| {
                items.iter().find_map(|item| {
                    (item.get("name")?.as_str()? == name)
                        .then(|| item.get("template")?.as_str())
                        .flatten()
                })
            };
            named("default")
                .or_else(|| items.first()?.get("template")?.as_str())
                .map(str::to_owned)
                .ok_or_else(|| {
                    Error::Template("chat_template list has no usable template".to_owned())
                })
        }
        other => Err(Error::Template(format!(
            "chat_template must be a string or a list, got {other}"
        ))),
    }
}

/// Rewrites `{% generation %}` / `{% endgeneration %}` (a `transformers`
/// extension that marks assistant tokens) into an always-true `if` block,
/// keeping the whitespace-control markers so the output is unchanged.
fn strip_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let tag = &rest[start..];
        let Some(end) = tag.find("%}") else {
            out.push_str(tag);
            return out;
        };
        let inner = &tag[2..end];
        let (open, body) = match inner.strip_prefix(['-', '+']) {
            Some(body) => (&inner[..1], body),
            None => ("", inner),
        };
        let (body, close) = match body.strip_suffix(['-', '+']) {
            Some(body) => (body, &inner[inner.len() - 1..]),
            None => (body, ""),
        };
        match body.trim() {
            "generation" => out.push_str(&format!("{{%{open} if true {close}%}}")),
            "endgeneration" => out.push_str(&format!("{{%{open} endif {close}%}}")),
            _ => out.push_str(&tag[..end + 2]),
        }
        rest = &tag[end + 2..];
    }
    out.push_str(rest);
    out
}

fn raise_exception(message: String) -> std::result::Result<JinjaValue, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
}

/// `tojson` with Python `json.dumps` semantics, as `transformers` defines it.
fn tojson(value: &JinjaValue, kwargs: Kwargs) -> std::result::Result<JinjaValue, minijinja::Error> {
    let indent: Option<JinjaValue> = kwargs.get("indent")?;
    let indent = match indent {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) if v.kind() == ValueKind::String => Some(v.as_str().unwrap_or_default().to_owned()),
        Some(v) => Some(" ".repeat(usize::try_from(v.clone()).unwrap_or(0))),
    };
    // Accepted for compatibility; key order is always preserved.
    let _: Option<bool> = kwargs.get("sort_keys")?;
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let mut out = String::new();
    write_json(value, indent.as_deref(), 0, &mut out)?;
    Ok(JinjaValue::from_safe_string(out))
}

fn write_json(
    value: &JinjaValue,
    indent: Option<&str>,
    depth: usize,
    out: &mut String,
) -> std::result::Result<(), minijinja::Error> {
    let newline = |out: &mut String, depth: usize| {
        if let Some(unit) = indent {
            out.push('\n');
            for _ in 0..depth {
                out.push_str(unit);
            }
        }
    };
    let item_sep = if indent.is_some() { "," } else { ", " };
    match value.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            let text = value.to_string();
            if let Ok(f) = f64::try_from(value.clone())
                && value.as_i64().is_none()
            {
                // Python prints floats with a fractional part (`1.0`).
                if f.is_finite() && f.fract() == 0.0 && !text.contains(['.', 'e', 'E']) {
                    out.push_str(&format!("{text}.0"));
                    return Ok(());
                }
            }
            out.push_str(&text);
        }
        ValueKind::String => write_json_string(value.as_str().unwrap_or_default(), out),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<JinjaValue> = value.try_iter()?.collect();
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                write_json(item, indent, depth + 1, out)?;
            }
            if !items.is_empty() {
                newline(out, depth);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let keys: Vec<JinjaValue> = value.try_iter()?.collect();
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                write_json_string(&key.to_string(), out);
                out.push_str(": ");
                write_json(&value.get_item(key)?, indent, depth + 1, out)?;
            }
            if !keys.is_empty() {
                newline(out, depth);
            }
            out.push('}');
        }
        _ => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("cannot serialize a {} to JSON", value.kind()),
            ));
        }
    }
    Ok(())
}

/// Writes a JSON string literal the way `json.dumps(ensure_ascii=False)` does.
fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(not(target_arch = "wasm32"))]
fn system_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(target_arch = "wasm32")]
fn system_now() -> i64 {
    // `SystemTime::now` panics on wasm32-unknown-unknown; the JS host passes
    // the time through `RenderOptions::now_unix_secs` instead.
    0
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// Converts days since 1970-01-01 to (year, month 1-12, day 1-31).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    // Howard Hinnant's algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// A subset of C `strftime` in UTC: `%Y %y %m %d %e %B %b %A %a %H %I %M %S
/// %p %j %%`. Unknown directives are copied through.
fn strftime(format: &str, unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let secs = unix_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let (hour, minute, second) = (secs / 3600, secs / 60 % 60, secs % 60);
    // 1970-01-01 was a Thursday (index 3 from Monday).
    let weekday = WEEKDAYS[(days + 3).rem_euclid(7) as usize];
    let month_name = MONTHS[month as usize - 1];
    let year_start = {
        // Days from 1970-01-01 to January 1st of `year`.
        let y = year - 1;
        365 * (year - 1970) + (y / 4 - y / 100 + y / 400) - (1969 / 4 - 1969 / 100 + 1969 / 400)
    };
    let day_of_year = days - year_start + 1;

    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('e') => out.push_str(&format!("{day:2}")),
            Some('B') => out.push_str(month_name),
            Some('b') => out.push_str(&month_name[..3]),
            Some('A') => out.push_str(weekday),
            Some('a') => out.push_str(&weekday[..3]),
            Some('H') => out.push_str(&format!("{hour:02}")),
            Some('I') => out.push_str(&format!("{:02}", (hour + 11) % 12 + 1)),
            Some('M') => out.push_str(&format!("{minute:02}")),
            Some('S') => out.push_str(&format!("{second:02}")),
            Some('p') => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            Some('j') => out.push_str(&format!("{day_of_year:03}")),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

    fn render(source: &str, messages: &[ChatMessage], options: &RenderOptions) -> String {
        ChatTemplate::new(source, SpecialTokens::default())
            .unwrap()
            .render(messages, options)
            .unwrap()
    }

    #[test]
    fn messages_with_parts_round_trip() {
        let m: ChatMessage = serde_json::from_value(json!({"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": "What is it?"},
            {"type": "image_url", "image_url": {"url": "data:..."}}
        ]}))
        .unwrap();
        assert_eq!(
            m.parts,
            [
                ContentPart::Image,
                ContentPart::Text("What is it?".to_owned()),
                ContentPart::Image
            ]
        );
        assert_eq!((m.content.as_str(), m.image_count()), ("What is it?", 2));
        assert_eq!(
            serde_json::to_value(&m).unwrap()["content"][0],
            json!({"type": "image"})
        );
        // Text-only lists and plain strings are the same message.
        let t: ChatMessage = serde_json::from_value(json!({"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}
        ]}))
        .unwrap();
        assert_eq!(t, ChatMessage::user("ab"));
        assert_eq!(
            serde_json::to_value(&t).unwrap(),
            json!({"role": "user", "content": "ab"})
        );
        let audio = json!({"role": "user", "content": [{"type": "audio"}]});
        assert!(serde_json::from_value::<ChatMessage>(audio).is_err());
    }

    #[test]
    fn renders_image_parts() {
        let template = "{% for m in messages %}{% for p in m['content'] %}{% if p.type == 'image' %}<image>{% else %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}";
        let out = render(
            template,
            &[ChatMessage::with_parts(
                "user",
                vec![ContentPart::Image, ContentPart::Text("Describe".to_owned())],
            )],
            &RenderOptions::default(),
        );
        assert_eq!(out, "<image>Describe");
    }

    #[test]
    fn renders_chatml() {
        let out = render(
            CHATML,
            &[ChatMessage::user("Hi")],
            &RenderOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
        );
        assert_eq!(
            out,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn trims_blocks_like_transformers() {
        let source = "{% for m in messages %}\n  {% if m.role == 'user' %}\n[{{ m.content }}]\n  {% endif %}\n{% endfor %}";
        let out = render(
            source,
            &[ChatMessage::user("a"), ChatMessage::assistant("b")],
            &RenderOptions::default(),
        );
        assert_eq!(out, "[a]\n");
    }

    #[test]
    fn passes_special_tokens_and_kwargs() {
        let special = SpecialTokens {
            bos_token: Some("<s>".to_owned()),
            eos_token: Some("</s>".to_owned()),
            ..Default::default()
        };
        let template = ChatTemplate::new(
            "{{ bos_token }}{% if enable_thinking is defined and not enable_thinking %}nothink{% endif %}{{ eos_token }}{{ tools is none }}",
            special,
        )
        .unwrap();
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".to_owned(), json!(false));
        let out = template
            .render(
                &[],
                &RenderOptions {
                    kwargs,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(out, "<s>nothink</s>True");
    }

    #[test]
    fn python_methods_and_loop_controls() {
        let source = "{% for m in messages %}{% if loop.index > 1 %}{% break %}{% endif %}{{ m.content.strip().upper() }}{{ m.content.startswith(' x') }}{% endfor %}{{ messages[::-1][0].content | trim }}";
        let out = render(
            source,
            &[ChatMessage::user(" xy "), ChatMessage::user("last")],
            &RenderOptions::default(),
        );
        assert_eq!(out, "XYTruelast");
    }

    #[test]
    fn raise_exception_fails_rendering() {
        let template = ChatTemplate::new(
            "{{ raise_exception('bad role') }}",
            SpecialTokens::default(),
        )
        .unwrap();
        let err = template.render(&[], &RenderOptions::default()).unwrap_err();
        assert!(err.to_string().contains("bad role"), "{err}");
    }

    #[test]
    fn tojson_matches_python() {
        let source = "{{ {'a': 1, 'b': [true, none, 'é\"\n'], 'c': 1.5} | tojson }}|{{ [1, 2] | tojson(indent=2) }}|{{ '<tag>' | tojson }}";
        let out = render(source, &[], &RenderOptions::default());
        assert_eq!(
            out,
            "{\"a\": 1, \"b\": [true, null, \"é\\\"\\n\"], \"c\": 1.5}|[\n  1,\n  2\n]|\"<tag>\""
        );
    }

    #[test]
    fn generation_tags_are_ignored() {
        let source = "{%- for m in messages -%}\n    {%- generation -%}\n    {{- m.content -}}\n    {%- endgeneration -%}\n{%- endfor -%}";
        let out = render(
            source,
            &[ChatMessage::assistant("x"), ChatMessage::assistant("y")],
            &RenderOptions::default(),
        );
        assert_eq!(out, "xy");
        assert_eq!(
            strip_generation_tags("{% generation %}a{%+ endgeneration -%}"),
            "{% if true %}a{%+ endif -%}"
        );
    }

    #[test]
    fn strftime_now_uses_the_given_time() {
        // 2024-02-29T13:05:09Z, a Thursday.
        let options = RenderOptions {
            now_unix_secs: Some(1_709_211_909),
            ..Default::default()
        };
        let out = render(
            "{{ strftime_now('%d %B %Y, %a %H:%M:%S %p %j %%') }}",
            &[],
            &options,
        );
        assert_eq!(out, "29 February 2024, Thu 13:05:09 PM 060 %");
        assert_eq!(strftime("%Y-%m-%d %A", 0), "1970-01-01 Thursday");
    }

    #[test]
    fn selects_template_source() {
        let jinja = "J";
        let config = json!({"chat_template": "T", "eos_token": "</s>"});
        let list = json!({"chat_template": [{"name": "tool_use", "template": "U"}, {"name": "default", "template": "D"}]});
        let side = json!({"chat_template": "S"});
        let pick = |a: Option<&str>, b: Option<&Value>, c: Option<&Value>| {
            ChatTemplate::from_checkpoint_files(a, b, c)
                .unwrap()
                .map(|t| t.render(&[], &RenderOptions::default()).unwrap())
        };
        assert_eq!(
            pick(Some(jinja), Some(&config), Some(&side)).as_deref(),
            Some("J")
        );
        assert_eq!(pick(None, Some(&config), Some(&side)).as_deref(), Some("T"));
        assert_eq!(pick(None, Some(&list), None).as_deref(), Some("D"));
        assert_eq!(
            pick(None, Some(&json!({})), Some(&side)).as_deref(),
            Some("S")
        );
        assert_eq!(pick(None, None, None), None);
        let template = ChatTemplate::from_checkpoint_files(Some("x"), Some(&config), None)
            .unwrap()
            .unwrap();
        assert_eq!(template.special_tokens().eos_token.as_deref(), Some("</s>"));
    }

    /// A reasoning model's template: reads the conversation backwards, splits
    /// and trims every message, and serializes it.
    const REASONING: &str = "\
{%- set ns = namespace(last=messages|length - 1, found=false) %}
{%- for message in messages[::-1] %}
{%- set index = (messages|length - 1) - loop.index0 %}
{%- if not ns.found and message.role == 'user' and not (message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
{%- set ns.found = true %}{%- set ns.last = index %}
{%- endif %}
{%- endfor %}
{%- for message in messages %}
{%- set content = message.content if message.content is string else '' %}
{%- set reasoning = '' %}
{%- if message.role == 'assistant' and '</think>' in content %}
{%- set reasoning = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}
{%- set content = content.split('</think>')[-1].lstrip('\\n') %}
{%- endif %}
{%- if message.role == 'assistant' and loop.index0 > ns.last %}
{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}
{%- else %}
{{- '<|im_start|>' + message.role + '\\n' + content | trim }}
{%- endif %}
{%- if message.role == 'tool' %}{{ message | tojson }}{% endif %}
{{- '<|im_end|>\\n' }}
{%- endfor %}";

    #[test]
    fn long_conversations_take_a_fraction_of_the_work_limit() {
        let text = "0123456789abcde\n".repeat(32);
        let messages: Vec<ChatMessage> = (0..2_000)
            .map(|i| match i % 4 {
                0 => ChatMessage::user(text.clone()),
                2 => ChatMessage::new("tool", text.clone()),
                _ => ChatMessage::assistant(format!("<think>\n{text}</think>\n\n{text}")),
            })
            .collect();
        for source in [CHATML, REASONING] {
            let mut template = ChatTemplate::new(source, SpecialTokens::default()).unwrap();
            template.env.set_fuel(Some(MAX_FUEL / 20));
            let out = template
                .render(&messages, &RenderOptions::default())
                .unwrap();
            assert!(out.len() > 1_000_000);
            assert_eq!(out.matches("<|im_end|>").count(), 2_000);
        }
    }

    /// Without a limit the loops run for days and the texts take gigabytes.
    #[test]
    fn endless_templates_are_errors() {
        let nested = "{% for a in range(100000) %}".repeat(3) + &"{% endfor %}".repeat(3);
        let doubling = "{% set ns = namespace(s='xxxxxxxxxxxxxxxx') %}{% for _ in range(40) %}\
                        {% set ns.s = ns.s + ns.s %}{% endfor %}{{ ns.s | length }}";
        let recursive = "{% macro f(n) %}{% if n %}{{ f(n - 1) }}{{ f(n - 1) }}{% endif %}\
                         {% endmacro %}{{ f(60) }}";
        for source in [
            nested.as_str(),
            "{{ 'aaaaaaaaaaaaaaaa' * 1000000000 }}",
            doubling,
            recursive,
        ] {
            let template = ChatTemplate::new(source, SpecialTokens::default()).unwrap();
            let rendered = template.render(&[], &RenderOptions::default());
            assert!(matches!(rendered, Err(Error::Template(_))), "{source}");
        }
    }

    #[test]
    fn invalid_templates_are_errors() {
        assert!(matches!(
            ChatTemplate::new("{% for %}", SpecialTokens::default()),
            Err(Error::Template(_))
        ));
    }
}
