//! Constrained decoding: JSON output, optionally following a JSON schema.
//!
//! A [`JsonGrammar`] describes the documents allowed: any JSON value, any
//! JSON object (OpenAI's `json_object` mode) or the subset of JSON Schema
//! listed below. A [`JsonMatcher`] reads output bytes one at a time with a
//! pushdown automaton and knows, after any prefix, which bytes may come
//! next. [`JsonMatcher::allowed_tokens`] turns that into a mask over the
//! vocabulary (with the bytes of every token from a [`TokenTable`]), which
//! generation applies to the logits before sampling.
//!
//! # Supported JSON Schema subset
//!
//! - `type`: `object`, `array`, `string`, `number`, `integer`, `boolean`,
//!   `null`, or a list of them without repetition;
//! - objects: `properties`, `required`, `additionalProperties` (`false`,
//!   `true` or a schema). Properties may come in any order, each at most
//!   once; an object with `properties` and no `additionalProperties` only
//!   accepts its listed properties (as OpenAI's structured outputs do);
//! - arrays: `items`, `minItems`, `maxItems`;
//! - `enum` and `const` (any JSON values, written compactly). Values the
//!   other keywords of the same schema refuse are left out; a schema that
//!   refuses all of them is rejected;
//! - `true` (any value). Annotations (`title`, `description`, `default`,
//!   `examples`...) are ignored.
//!
//! Keywords that would constrain the output in ways the matcher cannot check
//! (`pattern`, `format`, `minimum`, `minLength`, `anyOf`, `$ref`...) are
//! rejected with [`Error::Schema`] rather than silently ignored.
//!
//! # Limits
//!
//! Whitespace between tokens is allowed but runs are capped at
//! [`MAX_WHITESPACE`] bytes, numbers at [`MAX_NUMBER_LENGTH`] bytes and
//! nesting at [`MAX_DEPTH`] levels, so that a model cannot loop forever on
//! filler. String contents are not checked for valid UTF-8 across tokens.
//! A generation cut by its token limit stops in the middle of the document.

use std::sync::Arc;

use serde_json::Value;

use crate::error::{Error, Result};
use crate::size::clamped;

/// Longest run of whitespace accepted between two JSON tokens.
pub const MAX_WHITESPACE: usize = 24;
/// Longest number literal accepted.
pub const MAX_NUMBER_LENGTH: usize = 32;
/// Deepest nesting of arrays and objects (and of the matcher's stack).
pub const MAX_DEPTH: usize = 64;
/// Most properties an object schema may list.
pub const MAX_PROPERTIES: usize = 64;

type NodeId = usize;

/// One node of a compiled schema.
#[derive(Debug, Clone, PartialEq)]
enum Node {
    /// An object. Property names are kept JSON-escaped, without quotes, so
    /// that they compare with the raw output bytes.
    Object {
        properties: Vec<(Vec<u8>, NodeId)>,
        /// Bit `i` set: property `i` is required.
        required: u64,
        /// Schema of other properties; `None` forbids them.
        additional: Option<NodeId>,
    },
    Array {
        items: NodeId,
        min: usize,
        max: Option<usize>,
    },
    String,
    Number {
        integer: bool,
    },
    /// One of these exact serializations (`enum`, `const`, booleans, null).
    Literals(Vec<Vec<u8>>),
    /// Any of these nodes, picked by the first byte of the value.
    Union(Vec<NodeId>),
}

const ANY: NodeId = 0;

/// A compiled description of the JSON documents allowed.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonGrammar {
    nodes: Vec<Node>,
    root: NodeId,
}

impl JsonGrammar {
    /// The nodes every grammar starts with: `ANY` and its branches.
    fn base() -> Self {
        let nodes = vec![
            Node::Union(vec![1, 2, 3, 4, 5]),
            Node::Object {
                properties: Vec::new(),
                required: 0,
                additional: Some(ANY),
            },
            Node::Array {
                items: ANY,
                min: 0,
                max: None,
            },
            Node::String,
            Node::Number { integer: false },
            Node::Literals(vec![b"true".to_vec(), b"false".to_vec(), b"null".to_vec()]),
        ];
        Self { nodes, root: ANY }
    }

    /// Any JSON value.
    pub fn any_value() -> Self {
        Self::base()
    }

    /// Any JSON object (OpenAI's `response_format: {"type": "json_object"}`).
    pub fn any_object() -> Self {
        Self {
            root: 1,
            ..Self::base()
        }
    }

    /// Compiles a JSON schema (see the [module documentation](self) for the
    /// subset supported).
    pub fn from_schema(schema: &Value) -> Result<Self> {
        let mut grammar = Self::base();
        grammar.root = grammar.compile(schema, 0)?;
        Ok(grammar)
    }

    fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn compile(&mut self, schema: &Value, depth: usize) -> Result<NodeId> {
        if depth > MAX_DEPTH {
            return Err(Error::Schema(format!(
                "nested deeper than {MAX_DEPTH} levels"
            )));
        }
        let map = match schema {
            Value::Bool(true) => return Ok(ANY),
            Value::Bool(false) => {
                return Err(Error::Schema("`false` matches nothing".to_owned()));
            }
            Value::Object(map) => map,
            other => {
                return Err(Error::Schema(format!(
                    "a schema must be an object, got {other}"
                )));
            }
        };
        const UNSUPPORTED: &[&str] = &[
            "$ref",
            "$dynamicRef",
            "anyOf",
            "oneOf",
            "allOf",
            "not",
            "if",
            "then",
            "else",
            "pattern",
            "patternProperties",
            "propertyNames",
            "format",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "minLength",
            "maxLength",
            "minProperties",
            "maxProperties",
            "dependentRequired",
            "dependentSchemas",
            "uniqueItems",
            "prefixItems",
            "contains",
            "minContains",
            "maxContains",
            "unevaluatedProperties",
            "unevaluatedItems",
        ];
        if let Some(keyword) = UNSUPPORTED.iter().find(|k| map.contains_key(**k)) {
            return Err(Error::Schema(format!(
                "the `{keyword}` keyword is not supported by constrained decoding"
            )));
        }
        if map.contains_key("const") || map.contains_key("enum") {
            return self.compile_literals(map, depth);
        }
        let types: Vec<&str> = match map.get("type") {
            None if map.contains_key("properties")
                || map.contains_key("additionalProperties")
                || map.contains_key("required") =>
            {
                vec!["object"]
            }
            None if ["items", "minItems", "maxItems"]
                .iter()
                .any(|k| map.contains_key(*k)) =>
            {
                vec!["array"]
            }
            None => return Ok(ANY),
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(list)) if !list.is_empty() => list
                .iter()
                .map(|t| {
                    t.as_str().ok_or_else(|| {
                        Error::Schema(format!("`type` entries must be strings, got {t}"))
                    })
                })
                .collect::<Result<_>>()?,
            Some(other) => return Err(Error::Schema(format!("invalid `type`: {other}"))),
        };
        let mut branches = Vec::with_capacity(types.len());
        for (i, &t) in types.iter().enumerate() {
            // Also what keeps nested schemas from compiling to a number of
            // nodes exponential in their depth.
            if types[..i].contains(&t) {
                return Err(Error::Schema(format!("`type` lists `{t}` twice")));
            }
            let node = match t {
                "object" => self.compile_object(map, depth)?,
                "array" => {
                    let items = match map.get("items") {
                        Some(items) => self.compile(items, depth + 1)?,
                        None => ANY,
                    };
                    let min = count(map, "minItems")?.unwrap_or(0);
                    let max = count(map, "maxItems")?;
                    if max.is_some_and(|max| max < min) {
                        return Err(Error::Schema("`maxItems` is below `minItems`".to_owned()));
                    }
                    self.push(Node::Array { items, min, max })
                }
                "string" => 3,
                "number" => 4,
                // Every integer is a number, and a union settles on the first of
                // its branches that can start with a digit.
                "integer" if types.contains(&"number") => continue,
                "integer" => self.push(Node::Number { integer: true }),
                "boolean" => self.push(Node::Literals(vec![b"true".to_vec(), b"false".to_vec()])),
                "null" => self.push(Node::Literals(vec![b"null".to_vec()])),
                other => return Err(Error::Schema(format!("unknown type `{other}`"))),
            };
            branches.push(node);
        }
        Ok(if branches.len() == 1 {
            branches[0]
        } else {
            self.push(Node::Union(branches))
        })
    }

    /// The values of `enum` (of `const`, or both) that the rest of the
    /// schema accepts too.
    fn compile_literals(
        &mut self,
        map: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<NodeId> {
        let mut values: Vec<&Value> = match map.get("enum") {
            Some(values) => values
                .as_array()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| Error::Schema("`enum` must be a non-empty array".to_owned()))?
                .iter()
                .collect(),
            None => Vec::new(),
        };
        if let Some(value) = map.get("const") {
            if map.contains_key("enum") {
                values.retain(|v| *v == value);
            } else {
                values.push(value);
            }
        }
        let mut literals: Vec<Vec<u8>> = values.into_iter().map(compact).collect();

        let mut rest = map.clone();
        rest.remove("const");
        rest.remove("enum");
        let start = self.nodes.len();
        let root = self.compile(&Value::Object(rest), depth)?;
        if root != ANY {
            let rest = Arc::new(Self {
                nodes: std::mem::take(&mut self.nodes),
                root,
            });
            let accepts = |literal: &[u8]| {
                let mut matcher = JsonMatcher::new(Arc::clone(&rest));
                matcher.accept_bytes(literal) && matcher.is_accepting()
            };
            literals.retain_mut(|literal| {
                if accepts(literal) {
                    return true;
                }
                // `1.0` is an integer in a schema, written `1` where only
                // integers go.
                let whole = literal.strip_suffix(b".0").map(<[u8]>::to_vec);
                let Some(whole) = whole.filter(|whole| accepts(whole)) else {
                    return false;
                };
                *literal = whole;
                true
            });
            self.nodes = Arc::unwrap_or_clone(rest).nodes;
        }
        // Only the literals are matched against the output.
        self.nodes.truncate(start);
        if literals.is_empty() {
            return Err(Error::Schema(
                "no value of `enum` or `const` satisfies the other keywords of its schema"
                    .to_owned(),
            ));
        }
        Ok(self.push(Node::Literals(literals)))
    }

    fn compile_object(
        &mut self,
        map: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<NodeId> {
        let mut properties = Vec::new();
        if let Some(props) = map.get("properties") {
            let props = props
                .as_object()
                .ok_or_else(|| Error::Schema("`properties` must be an object".to_owned()))?;
            if props.len() > MAX_PROPERTIES {
                return Err(Error::Schema(format!(
                    "{} properties; at most {MAX_PROPERTIES} are supported",
                    props.len()
                )));
            }
            for (name, schema) in props {
                let node = self.compile(schema, depth + 1)?;
                properties.push((escaped(name), node));
            }
        }
        let additional = match map.get("additionalProperties") {
            None if properties.is_empty() => Some(ANY),
            None | Some(Value::Bool(false)) => None,
            Some(schema) => Some(self.compile(schema, depth + 1)?),
        };
        let mut required = 0u64;
        if let Some(names) = map.get("required") {
            let names = names
                .as_array()
                .ok_or_else(|| Error::Schema("`required` must be an array".to_owned()))?;
            for name in names {
                let name = name.as_str().ok_or_else(|| {
                    Error::Schema("`required` entries must be strings".to_owned())
                })?;
                let key = escaped(name);
                match properties.iter().position(|(k, _)| *k == key) {
                    Some(i) => required |= 1 << i,
                    None => {
                        return Err(Error::Schema(format!(
                            "required property `{name}` is not listed in `properties`"
                        )));
                    }
                }
            }
        }
        Ok(self.push(Node::Object {
            properties,
            required,
            additional,
        }))
    }
}

/// A JSON value written compactly, as the literal the output must match.
fn compact(value: &Value) -> Vec<u8> {
    value.to_string().into_bytes()
}

/// A property name as it appears between the quotes of a JSON key.
fn escaped(name: &str) -> Vec<u8> {
    let quoted = Value::String(name.to_owned()).to_string().into_bytes();
    quoted[1..quoted.len() - 1].to_vec()
}

/// The key `raw` (the bytes between its quotes) as [`escaped`] spells it:
/// `\u0061` names the property `a`. A key that names nothing (a lone
/// surrogate) stays as it is.
fn canonical(raw: Vec<u8>) -> Vec<u8> {
    if !raw.contains(&b'\\') {
        return raw;
    }
    let quoted = [b"\"", &raw[..], b"\""].concat();
    serde_json::from_slice::<String>(&quoted).map_or(raw, |name| escaped(&name))
}

fn count(map: &serde_json::Map<String, Value>, key: &str) -> Result<Option<usize>> {
    match map.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|n| Some(clamped(n)))
            .ok_or_else(|| Error::Schema(format!("`{key}` must be a non-negative integer"))),
    }
}

/// Escape state inside a string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Escape {
    None,
    Backslash,
    /// Hex digits still expected after `\u`.
    Unicode(u8),
}

/// Position inside a number literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Num {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

impl Num {
    fn is_complete(self) -> bool {
        matches!(self, Self::Zero | Self::Int | Self::Frac | Self::ExpDigits)
    }

    /// The state after `b`, if `b` continues the number.
    fn next(self, b: u8, integer: bool) -> Option<Self> {
        let digit = b.is_ascii_digit();
        let exp = matches!(b, b'e' | b'E') && !integer;
        Some(match self {
            Self::Minus if b == b'0' => Self::Zero,
            Self::Minus if digit => Self::Int,
            Self::Zero | Self::Int if b == b'.' && !integer => Self::Dot,
            Self::Zero | Self::Int | Self::Frac if exp => Self::Exp,
            Self::Int if digit => Self::Int,
            Self::Dot | Self::Frac if digit => Self::Frac,
            Self::Exp if matches!(b, b'+' | b'-') => Self::ExpSign,
            Self::Exp | Self::ExpSign | Self::ExpDigits if digit => Self::ExpDigits,
            _ => return None,
        })
    }
}

/// Position inside an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Obj {
    /// After `{`.
    Open,
    /// A key is being read (child frame).
    Key,
    /// After a key, before `:`.
    Colon,
    /// A value is being read (child frame).
    Value,
    /// After a value, before `,` or `}`.
    AfterValue,
    /// After `,`.
    Comma,
}

/// Position inside an array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arr {
    Open,
    Value,
    AfterValue,
    Comma,
}

/// One level of the matcher's stack.
#[derive(Debug, Clone, PartialEq)]
enum Frame {
    /// A value of this node is expected (leading whitespace allowed).
    Value(NodeId),
    Object {
        node: NodeId,
        state: Obj,
        /// Bit `i`: property `i` already present.
        used: u64,
        /// Node of the value being read (set by its key).
        value: NodeId,
    },
    Array {
        node: NodeId,
        state: Arr,
        count: usize,
    },
    /// String contents. `key` buffers the raw bytes of an object key whose
    /// value schema depends on it.
    Str {
        escape: Escape,
        key: Option<Vec<u8>>,
    },
    /// The key of an object that only accepts its listed properties.
    Key {
        buf: Vec<u8>,
    },
    Number {
        integer: bool,
        state: Num,
        len: usize,
    },
    Literal {
        node: NodeId,
        buf: Vec<u8>,
    },
}

/// What a frame did with a byte.
enum Action {
    /// The byte was consumed (the frame may have changed in place).
    Consumed,
    Reject,
    /// The frame changed in place; feed it the byte again.
    Again,
    /// Push a child; `consumed` tells whether it took the byte.
    Push {
        frame: Frame,
        consumed: bool,
    },
    /// The frame is complete; `consumed` tells whether the byte was its
    /// last one (otherwise the byte belongs to the parent).
    Pop {
        key: Option<Vec<u8>>,
        consumed: bool,
    },
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Whether a value of `node` may start with `b`.
fn starts(nodes: &[Node], node: NodeId, b: u8) -> bool {
    match &nodes[node] {
        Node::Object { .. } => b == b'{',
        Node::Array { .. } => b == b'[',
        Node::String => b == b'"',
        Node::Number { .. } => b == b'-' || b.is_ascii_digit(),
        Node::Literals(list) => list.iter().any(|l| l.first() == Some(&b)),
        Node::Union(branches) => branches.iter().any(|&n| starts(nodes, n, b)),
    }
}

/// Whether an object accepts another key after those in `used`.
fn more_keys(node: &Node, used: u64) -> bool {
    match node {
        Node::Object {
            properties,
            additional,
            ..
        } => additional.is_some() || (0..properties.len()).any(|i| used & (1 << i) == 0),
        _ => false,
    }
}

/// Whether an object may close with the keys in `used`.
fn may_close(node: &Node, used: u64) -> bool {
    match node {
        Node::Object { required, .. } => required & !used == 0,
        _ => false,
    }
}

/// The frame reading an object key.
fn key_frame(node: &Node) -> Frame {
    match node {
        Node::Object {
            additional: None, ..
        } => Frame::Key { buf: Vec::new() },
        Node::Object { properties, .. } if properties.is_empty() => Frame::Str {
            escape: Escape::None,
            key: None,
        },
        _ => Frame::Str {
            escape: Escape::None,
            key: Some(Vec::new()),
        },
    }
}

/// Feeds `b` to the top frame.
fn step(nodes: &[Node], top: &mut Frame, parent: Option<&Frame>, b: u8) -> Action {
    let ws = is_ws(b);
    match top {
        Frame::Value(node) => {
            if ws {
                return Action::Consumed;
            }
            let node = *node;
            *top = match &nodes[node] {
                Node::Object { .. } if b == b'{' => Frame::Object {
                    node,
                    state: Obj::Open,
                    used: 0,
                    value: ANY,
                },
                Node::Array { .. } if b == b'[' => Frame::Array {
                    node,
                    state: Arr::Open,
                    count: 0,
                },
                Node::String if b == b'"' => Frame::Str {
                    escape: Escape::None,
                    key: None,
                },
                Node::Number { integer } => {
                    let state = match b {
                        b'-' => Num::Minus,
                        b'0' => Num::Zero,
                        b'1'..=b'9' => Num::Int,
                        _ => return Action::Reject,
                    };
                    Frame::Number {
                        integer: *integer,
                        state,
                        len: 1,
                    }
                }
                Node::Literals(list) if list.iter().any(|l| l.first() == Some(&b)) => {
                    Frame::Literal { node, buf: vec![b] }
                }
                Node::Union(branches) => {
                    return match branches.iter().find(|&&n| starts(nodes, n, b)) {
                        Some(&branch) => {
                            *top = Frame::Value(branch);
                            Action::Again
                        }
                        None => Action::Reject,
                    };
                }
                _ => return Action::Reject,
            };
            Action::Consumed
        }
        Frame::Object {
            node,
            state,
            used,
            value,
        } => {
            let object = &nodes[*node];
            match state {
                Obj::Open | Obj::Comma => {
                    if ws {
                        Action::Consumed
                    } else if b == b'"' && more_keys(object, *used) {
                        *state = Obj::Key;
                        Action::Push {
                            frame: key_frame(object),
                            consumed: true,
                        }
                    } else if b == b'}' && *state == Obj::Open && may_close(object, *used) {
                        Action::Pop {
                            key: None,
                            consumed: true,
                        }
                    } else {
                        Action::Reject
                    }
                }
                Obj::Colon => {
                    if ws {
                        Action::Consumed
                    } else if b == b':' {
                        *state = Obj::Value;
                        Action::Push {
                            frame: Frame::Value(*value),
                            consumed: true,
                        }
                    } else {
                        Action::Reject
                    }
                }
                Obj::AfterValue => {
                    if ws {
                        Action::Consumed
                    } else if b == b',' && more_keys(object, *used) {
                        *state = Obj::Comma;
                        Action::Consumed
                    } else if b == b'}' && may_close(object, *used) {
                        Action::Pop {
                            key: None,
                            consumed: true,
                        }
                    } else {
                        Action::Reject
                    }
                }
                Obj::Key | Obj::Value => Action::Reject,
            }
        }
        Frame::Array { node, state, count } => {
            let Node::Array { items, min, max } = &nodes[*node] else {
                return Action::Reject;
            };
            let room = max.is_none_or(|max| *count < max);
            match state {
                Arr::Open | Arr::Comma => {
                    if ws {
                        Action::Consumed
                    } else if b == b']' && *state == Arr::Open && *min == 0 {
                        Action::Pop {
                            key: None,
                            consumed: true,
                        }
                    } else if room {
                        *state = Arr::Value;
                        Action::Push {
                            frame: Frame::Value(*items),
                            consumed: false,
                        }
                    } else {
                        Action::Reject
                    }
                }
                Arr::AfterValue => {
                    if ws {
                        Action::Consumed
                    } else if b == b',' && room {
                        *state = Arr::Comma;
                        Action::Consumed
                    } else if b == b']' && *count >= *min {
                        Action::Pop {
                            key: None,
                            consumed: true,
                        }
                    } else {
                        Action::Reject
                    }
                }
                Arr::Value => Action::Reject,
            }
        }
        Frame::Str { escape, key } => {
            match *escape {
                Escape::None => match b {
                    b'"' => {
                        return Action::Pop {
                            key: key.take(),
                            consumed: true,
                        };
                    }
                    b'\\' => *escape = Escape::Backslash,
                    0..0x20 => return Action::Reject,
                    _ => {}
                },
                Escape::Backslash => match b {
                    b'u' => *escape = Escape::Unicode(4),
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        *escape = Escape::None;
                    }
                    _ => return Action::Reject,
                },
                Escape::Unicode(n) => {
                    if !b.is_ascii_hexdigit() {
                        return Action::Reject;
                    }
                    *escape = if n > 1 {
                        Escape::Unicode(n - 1)
                    } else {
                        Escape::None
                    };
                }
            }
            if let Some(key) = key {
                key.push(b);
            }
            Action::Consumed
        }
        Frame::Key { buf } => {
            let Some(Frame::Object { node, used, .. }) = parent else {
                return Action::Reject;
            };
            let Node::Object { properties, .. } = &nodes[*node] else {
                return Action::Reject;
            };
            let unused = || {
                properties
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| used & (1 << i) == 0)
                    .map(|(_, (name, _))| name)
            };
            let extends = |name: &Vec<u8>| {
                name.len() > buf.len() && name.starts_with(buf) && name[buf.len()] == b
            };
            if unused().any(extends) {
                buf.push(b);
                Action::Consumed
            } else if b == b'"' && unused().any(|name| name == buf) {
                Action::Pop {
                    key: Some(std::mem::take(buf)),
                    consumed: true,
                }
            } else {
                Action::Reject
            }
        }
        Frame::Number {
            integer,
            state,
            len,
        } => match state.next(b, *integer) {
            // The last byte must complete the number (not `.` or `e`), or
            // nothing could follow it.
            Some(next) if *len + usize::from(!next.is_complete()) < MAX_NUMBER_LENGTH => {
                *state = next;
                *len += 1;
                Action::Consumed
            }
            Some(_) => Action::Reject,
            None if state.is_complete() => Action::Pop {
                key: None,
                consumed: false,
            },
            None => Action::Reject,
        },
        Frame::Literal { node, buf } => {
            let Node::Literals(list) = &nodes[*node] else {
                return Action::Reject;
            };
            let extends =
                |l: &Vec<u8>| l.len() > buf.len() && l.starts_with(buf) && l[buf.len()] == b;
            if list.iter().any(extends) {
                buf.push(b);
                Action::Consumed
            } else if list.iter().any(|l| l == buf) {
                Action::Pop {
                    key: None,
                    consumed: false,
                }
            } else {
                Action::Reject
            }
        }
    }
}

/// Tells the parent of a finished frame about it.
fn child_done(nodes: &[Node], stack: &mut [Frame], key: Option<Vec<u8>>) -> bool {
    let Some(parent) = stack.last_mut() else {
        return true; // The root value is complete.
    };
    match parent {
        Frame::Object {
            node,
            state,
            used,
            value,
        } => {
            let Node::Object {
                properties,
                additional,
                ..
            } = &nodes[*node]
            else {
                return false;
            };
            match state {
                Obj::Key => {
                    let key = canonical(key.unwrap_or_default());
                    match properties.iter().position(|(k, _)| *k == key) {
                        // Each property at most once.
                        Some(i) if *used & (1 << i) != 0 => return false,
                        Some(i) => {
                            *used |= 1 << i;
                            *value = properties[i].1;
                        }
                        None => match additional {
                            Some(additional) => *value = *additional,
                            None => return false,
                        },
                    }
                    *state = Obj::Colon;
                    true
                }
                Obj::Value => {
                    *state = Obj::AfterValue;
                    true
                }
                _ => false,
            }
        }
        Frame::Array { state, count, .. } if *state == Arr::Value => {
            *state = Arr::AfterValue;
            *count += 1;
            true
        }
        _ => false,
    }
}

/// Reads output bytes against a [`JsonGrammar`].
#[derive(Debug, Clone, PartialEq)]
pub struct JsonMatcher {
    grammar: Arc<JsonGrammar>,
    stack: Vec<Frame>,
    /// Consecutive whitespace bytes just read outside strings.
    whitespace: usize,
}

impl JsonMatcher {
    /// A matcher at the start of the document.
    pub fn new(grammar: Arc<JsonGrammar>) -> Self {
        let root = grammar.root;
        Self {
            grammar,
            stack: vec![Frame::Value(root)],
            whitespace: 0,
        }
    }

    /// Whether the document is complete, so generation may end here. A
    /// number or literal at the top level is complete as soon as it is
    /// valid.
    pub fn is_accepting(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Number { state, .. }] => state.is_complete(),
            [Frame::Literal { node, buf }] => match &self.grammar.nodes[*node] {
                Node::Literals(list) => list.iter().any(|l| l == buf),
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether the document is closed: nothing but the end of the output may
    /// follow (a closed object or array, or a literal such as `true` that
    /// nothing can extend).
    pub fn is_finished(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Literal { node, buf }] => match &self.grammar.nodes[*node] {
                Node::Literals(list) => {
                    list.iter().any(|l| l == buf)
                        && !list
                            .iter()
                            .any(|l| l.len() > buf.len() && l.starts_with(buf))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Reads `bytes`; returns `false` (leaving the matcher in an unspecified
    /// state) if they do not continue a valid document.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.accept(b))
    }

    /// Reads token `id` of `table`; special tokens are rejected.
    pub fn accept_token(&mut self, table: &TokenTable, id: u32) -> bool {
        match table.bytes(id) {
            Some(bytes) => self.accept_bytes(bytes),
            None => false,
        }
    }

    /// Reads one byte; returns `false` if it cannot come next.
    pub fn accept(&mut self, b: u8) -> bool {
        let Self {
            grammar,
            stack,
            whitespace,
        } = self;
        let nodes = &grammar.nodes;
        loop {
            let Some((top, rest)) = stack.split_last_mut() else {
                return false;
            };
            match step(nodes, top, rest.last(), b) {
                Action::Consumed => break,
                Action::Reject => return false,
                Action::Again => {}
                Action::Push { frame, consumed } => {
                    if stack.len() >= MAX_DEPTH {
                        return false;
                    }
                    stack.push(frame);
                    if consumed {
                        break;
                    }
                }
                Action::Pop { key, consumed } => {
                    stack.pop();
                    if !child_done(nodes, stack, key) {
                        return false;
                    }
                    if consumed {
                        break;
                    }
                }
            }
        }
        let in_string = matches!(
            stack.last(),
            Some(Frame::Str { .. } | Frame::Key { .. } | Frame::Literal { .. })
        );
        if is_ws(b) && !in_string {
            *whitespace += 1;
            if *whitespace > MAX_WHITESPACE {
                return false;
            }
        } else {
            *whitespace = 0;
        }
        true
    }

    /// Marks in `allowed` (one entry per token of `table`) the tokens whose
    /// bytes continue the document. Special tokens are left unmarked: the
    /// caller decides about end-of-sequence tokens with
    /// [`JsonMatcher::is_accepting`].
    pub fn allowed_tokens(&self, table: &TokenTable, allowed: &mut [bool]) {
        allowed.fill(false);
        // Inside plain string contents, tokens of plain text bytes are
        // always valid: no need to run them.
        let plain_ok = matches!(
            self.stack.last(),
            Some(Frame::Str {
                escape: Escape::None,
                ..
            })
        );
        for (first, bucket) in table.by_first.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut after_first = self.clone();
            if !after_first.accept(first as u8) {
                continue;
            }
            for &id in bucket {
                let ok = (plain_ok && table.plain[id as usize]) || {
                    let bytes = table.bytes[id as usize].as_deref().unwrap_or_default();
                    after_first.clone().accept_bytes(&bytes[1..])
                };
                if ok && let Some(slot) = allowed.get_mut(id as usize) {
                    *slot = true;
                }
            }
        }
    }
}

/// The bytes of every token of a vocabulary, indexed for
/// [`JsonMatcher::allowed_tokens`].
#[derive(Debug, Clone)]
pub struct TokenTable {
    bytes: Vec<Option<Box<[u8]>>>,
    /// Ids of the tokens with text, by first byte.
    by_first: Vec<Vec<u32>>,
    /// Tokens made only of bytes valid anywhere in a string: no quote, no
    /// backslash, no control character.
    plain: Vec<bool>,
}

impl TokenTable {
    /// Indexes a vocabulary: entry `i` holds the bytes of token `i`, `None`
    /// for special tokens (see [`crate::Tokenizer::vocabulary_bytes`]).
    pub fn new(vocabulary: Vec<Option<Vec<u8>>>) -> Self {
        let mut by_first = vec![Vec::new(); 256];
        let mut plain = Vec::with_capacity(vocabulary.len());
        let bytes: Vec<Option<Box<[u8]>>> = vocabulary
            .into_iter()
            .enumerate()
            .map(|(id, bytes)| {
                let bytes = bytes.filter(|b| !b.is_empty());
                plain.push(
                    bytes
                        .as_ref()
                        .is_some_and(|b| b.iter().all(|&c| c >= 0x20 && c != b'"' && c != b'\\')),
                );
                if let Some(first) = bytes.as_ref().map(|b| b[0]) {
                    by_first[first as usize].push(id as u32);
                }
                bytes.map(Vec::into_boxed_slice)
            })
            .collect();
        Self {
            bytes,
            by_first,
            plain,
        }
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The bytes of token `id` (`None` for special tokens).
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize)?.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn matches(grammar: &JsonGrammar, text: &str) -> bool {
        let mut m = JsonMatcher::new(Arc::new(grammar.clone()));
        m.accept_bytes(text.as_bytes()) && m.is_accepting()
    }

    /// Whether `text` is a valid prefix (it may still need more bytes).
    fn prefix(grammar: &JsonGrammar, text: &str) -> bool {
        JsonMatcher::new(Arc::new(grammar.clone())).accept_bytes(text.as_bytes())
    }

    #[test]
    fn an_escaped_key_is_the_property_it_spells() {
        let schema = json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b/c": {"type": "integer"}},
            "additionalProperties": true,
        });
        let g = JsonGrammar::from_schema(&schema).unwrap();
        assert!(matches(&g, r#"{"\u0061": 1, "b\/c": 2, "\u0062": "x"}"#));
        assert!(!prefix(&g, r#"{"\u0061": "x"#));
        assert!(!prefix(&g, r#"{"b\/c": "x"#));
        // Each property at most once, however it is spelled.
        assert!(!prefix(&g, r#"{"a": 1, "\u0061":"#));
        // A lone surrogate names no property.
        assert!(matches(&g, r#"{"\ud800": "x"}"#));
    }

    #[test]
    fn any_value_accepts_json() {
        let g = JsonGrammar::any_value();
        for text in [
            r#"{"a": [1, -2.5e3, true, false, null, "x\"\u00e9\n"], "b": {}}"#,
            "[]",
            "0",
            "-0.5",
            "1E+2",
            r#""""#,
            "null",
            " \n {\"k\" :\t[ ] }",
            "\"caf\u{e9} \u{1f642}\"",
        ] {
            assert!(matches(&g, text), "{text}");
            assert!(serde_json::from_str::<Value>(text).is_ok());
        }
        for text in [
            "{,}",
            "[1,]",
            "01",
            "1.",
            "-",
            "tru",
            "{\"a\" 1}",
            "\"\\x\"",
            "\"a\nb\"",
            "{} {}",
            "[1 2]",
            "{'a': 1}",
        ] {
            assert!(!matches(&g, text), "{text}");
        }
        // Prefixes of valid documents are accepted but not complete.
        assert!(prefix(&g, "{\"a\": [1, 2"));
        assert!(!matches(&g, "{\"a\": [1, 2"));
    }

    /// On wasm32 the low 32 bits of these counts are 0 and 1.
    #[test]
    fn item_counts_above_32_bits_do_not_wrap() {
        let g = |key: &str, count: u64| {
            JsonGrammar::from_schema(&json!({"type": "array", key: count})).unwrap()
        };
        assert!(matches(&g("maxItems", 1 << 32), "[1, 2]"));
        assert!(!matches(&g("minItems", (1 << 32) + 1), "[1, 2]"));
    }

    #[test]
    fn json_object_mode_needs_an_object() {
        let g = JsonGrammar::any_object();
        assert!(matches(&g, r#"{"x": [1, {"y": null}]}"#));
        assert!(!prefix(&g, "["));
        assert!(!prefix(&g, "1"));
        // Nothing may follow the closing brace.
        assert!(!prefix(&g, "{} "));
    }

    #[test]
    fn whitespace_runs_are_capped() {
        let g = JsonGrammar::any_object();
        assert!(prefix(&g, &format!("{{{}", " ".repeat(MAX_WHITESPACE))));
        assert!(!prefix(
            &g,
            &format!("{{{}", " ".repeat(MAX_WHITESPACE + 1))
        ));
        // Spaces inside strings are text.
        assert!(prefix(&g, &format!("{{\"{}", " ".repeat(100))));
    }

    #[test]
    fn schema_objects() {
        let g = JsonGrammar::from_schema(&json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "ignored"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                "role": {"enum": ["admin", "user", 3]},
                "nick": {"type": ["string", "null"]}
            },
            "required": ["name", "age"]
        }))
        .unwrap();
        assert!(matches(&g, r#"{"name": "Ana", "age": 31}"#));
        assert!(matches(
            &g,
            r#"{"age": 31, "name": "Ana", "role": "user", "tags": ["a", "b"]}"#
        ));
        assert!(matches(&g, r#"{"name":"A","age":-1,"role":3,"nick":null}"#));
        assert!(matches(&g, r#"{"name":"A","age":1,"nick":"x"}"#));
        // Missing required property.
        assert!(!matches(&g, r#"{"name": "Ana"}"#));
        // Unknown and duplicated properties.
        assert!(!prefix(&g, r#"{"email""#));
        assert!(!prefix(&g, r#"{"nam""#));
        assert!(!prefix(&g, r#"{"name": "a", "name""#));
        // Types.
        assert!(!prefix(&g, r#"{"age": 1.5"#));
        assert!(!prefix(&g, r#"{"age": "1""#));
        assert!(!prefix(&g, r#"{"role": "guest""#));
        assert!(!prefix(&g, r#"{"tags": ["a", "b", "#));
        assert!(!prefix(&g, r#"{"nick": 1"#));
    }

    #[test]
    fn schema_variants() {
        let any_props = JsonGrammar::from_schema(&json!({
            "properties": {"a": {"type": "number"}},
            "additionalProperties": {"type": "boolean"}
        }))
        .unwrap();
        assert!(matches(&any_props, r#"{"a": 1, "b": true}"#));
        assert!(!prefix(&any_props, r#"{"b": 1"#));
        assert!(!prefix(&any_props, r#"{"a": true"#));

        let array =
            JsonGrammar::from_schema(&json!({"items": {"const": {"k": [1]}}, "minItems": 1}))
                .unwrap();
        assert!(matches(&array, r#"[{"k":[1]}, {"k":[1]}]"#));
        assert!(!matches(&array, "[]"));
        assert!(!prefix(&array, r#"[{"k": "#));

        let boolean = JsonGrammar::from_schema(&json!({"enum": [1, 12, true]})).unwrap();
        let mut m = JsonMatcher::new(Arc::new(boolean));
        assert!(
            m.clone().accept_bytes(b"true") && {
                let mut t = m.clone();
                t.accept_bytes(b"true");
                t.is_finished()
            }
        );
        // `1` is complete but may still become `12`.
        assert!(m.accept_bytes(b"1") && m.is_accepting() && !m.is_finished());
        assert!(m.accept_bytes(b"2") && m.is_finished());

        let number = JsonGrammar::from_schema(&json!({"type": "number"})).unwrap();
        assert!(matches(&number, "12.5"));
        assert!(!prefix(&number, "\"12\""));

        let truthy = JsonGrammar::from_schema(&json!(true)).unwrap();
        assert!(matches(&truthy, "[1]"));
    }

    #[test]
    fn unsupported_schemas_are_rejected() {
        for schema in [
            json!({"type": "string", "pattern": "^a"}),
            json!({"anyOf": [{"type": "string"}]}),
            json!({"$ref": "#/$defs/x"}),
            json!({"type": "integer", "minimum": 0}),
            json!({"type": "date"}),
            json!({"properties": {"a": {}}, "required": ["b"]}),
            json!({"enum": []}),
            json!(false),
            json!("object"),
        ] {
            assert!(
                matches!(JsonGrammar::from_schema(&schema), Err(Error::Schema(_))),
                "{schema}"
            );
        }
    }

    #[test]
    fn allowed_tokens_follow_the_grammar() {
        let vocabulary: Vec<Option<Vec<u8>>> = [
            Some("{"),
            Some("}"),
            Some("{\""),
            Some("\""),
            Some("name"),
            Some("\":"),
            Some(" \""),
            Some("Ana"),
            Some("\"}"),
            Some("x\""),
            None,
            Some("\n"),
            Some("na"),
        ]
        .into_iter()
        .map(|t| t.map(|s| s.as_bytes().to_vec()))
        .collect();
        let table = TokenTable::new(vocabulary);
        let schema = json!({"properties": {"name": {"type": "string"}}, "required": ["name"]});
        let mut m = JsonMatcher::new(Arc::new(JsonGrammar::from_schema(&schema).unwrap()));
        let mut allowed = vec![false; table.len()];
        let mut allowed_ids = |m: &JsonMatcher| {
            m.allowed_tokens(&table, &mut allowed);
            (0..table.len() as u32)
                .filter(|&i| allowed[i as usize])
                .collect::<Vec<_>>()
        };
        assert_eq!(allowed_ids(&m), [0, 2, 11]);
        for id in [2, 4, 5, 6, 7] {
            assert!(m.accept_token(&table, id), "token {id}");
            assert!(!m.is_accepting());
        }
        // Inside the string: plain text, the closing quote and its variants.
        assert_eq!(allowed_ids(&m), [0, 1, 2, 3, 4, 6, 7, 8, 9, 12]);
        assert!(m.accept_token(&table, 8));
        assert!(m.is_accepting() && m.is_finished());
        assert!(allowed_ids(&m).is_empty());
        assert!(!m.clone().accept_token(&table, 10));
    }

    #[test]
    fn long_numbers_never_dead_end() {
        let grammar = Arc::new(JsonGrammar::from_schema(&json!({"type": "number"})).unwrap());
        // Every way to reach the length limit inside a number: the byte
        // after it must complete the number or not be accepted at all.
        for filler in 1..MAX_NUMBER_LENGTH {
            for tail in [".", "e", "E+", ".5e-", "e-"] {
                let mut m = JsonMatcher::new(Arc::clone(&grammar));
                let text = format!("{}{tail}", "1".repeat(filler));
                if m.accept_bytes(text.as_bytes()) {
                    assert!(
                        m.is_accepting() || (0..=255).any(|b| m.clone().accept(b)),
                        "nothing can follow {text}"
                    );
                }
            }
        }
        assert!(prefix(&grammar, &"1".repeat(MAX_NUMBER_LENGTH)));
        assert!(!prefix(&grammar, &"1".repeat(MAX_NUMBER_LENGTH + 1)));
        let longest = format!("{}.5", "1".repeat(MAX_NUMBER_LENGTH - 2));
        assert!(matches(&grammar, &longest));
    }

    #[test]
    fn random_documents_never_dead_end() {
        let schemas = [
            json!(true),
            json!({"type": "object"}),
            json!({
                "properties": {
                    "n": {"type": ["number", "null"]},
                    "list": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3},
                    "kind": {"enum": ["a", "ab", 1.5e10, [1, "x"]]},
                    "any": true
                },
                "required": ["n", "list"]
            }),
        ];
        // Brackets and number characters are frequent, so that the limits
        // on nesting and on numbers are reached.
        let bytes = b"[[[[{{\"\"::,,]}0123456789..eE+-- \\untrueflsab";
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for schema in &schemas {
            let grammar = Arc::new(JsonGrammar::from_schema(schema).unwrap());
            for run in 0..60 {
                let mut m = JsonMatcher::new(Arc::clone(&grammar));
                let mut text = Vec::new();
                for _ in 0..400 {
                    let allowed: Vec<u8> = bytes
                        .iter()
                        .copied()
                        .filter(|&b| m.clone().accept(b))
                        .collect();
                    if allowed.is_empty() {
                        let open = (0..=255).any(|b| m.clone().accept(b));
                        assert!(
                            open || m.is_accepting(),
                            "{schema}, run {run}: nothing can follow {}",
                            String::from_utf8_lossy(&text)
                        );
                        break;
                    }
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let b = allowed[(state % allowed.len() as u64) as usize];
                    assert!(m.accept(b));
                    text.push(b);
                }
            }
        }
    }

    #[test]
    fn enum_and_const_keep_the_other_constraints() {
        let accepts = |schema: Value, yes: &[&str], no: &[&str]| {
            let g = JsonGrammar::from_schema(&schema).unwrap();
            for text in yes {
                assert!(matches(&g, text), "{schema} refuses {text}");
            }
            for text in no {
                assert!(!matches(&g, text), "{schema} accepts {text}");
            }
        };
        accepts(
            json!({"type": "integer", "enum": [1, "wrong", 2.5, 12, null]}),
            &["1", "12"],
            &["\"wrong\"", "2.5", "null"],
        );
        accepts(
            json!({"type": "integer", "enum": [1.0, -3.0, 2.5, "4.0"]}),
            &["1", "-3"],
            &["1.0", "2.5", "\"4.0\"", "4"],
        );
        accepts(json!({"type": "number", "const": 1.0}), &["1.0"], &[]);
        accepts(
            json!({"type": ["string", "null"], "enum": ["a", 1, null]}),
            &["\"a\"", "null"],
            &["1"],
        );
        accepts(
            json!({"type": "array", "items": {"type": "integer"}, "maxItems": 2,
                   "enum": [[1], [1, 2, 3], ["a"], []]}),
            &["[1]", "[]"],
            &["[1,2,3]", "[\"a\"]"],
        );
        accepts(
            json!({"properties": {"a": {"type": "string", "enum": ["x", 1]}}, "required": ["a"],
                   "enum": [{"a": "x"}, {"a": 1}, {}, {"b": 1}]}),
            &["{\"a\":\"x\"}"],
            &["{\"a\":1}", "{}", "{\"b\":1}"],
        );
        accepts(json!({"const": 1, "enum": [1, 2]}), &["1"], &["2"]);
        // An integer or a number is a number, in either order.
        for types in [json!(["integer", "number"]), json!(["number", "integer"])] {
            accepts(
                json!({"type": types, "enum": [1.5, 2]}),
                &["1.5", "2"],
                &["1"],
            );
            accepts(json!({"type": types}), &["1.5", "2"], &["\"1\""]);
        }
        accepts(json!({"type": "null", "const": null}), &["null"], &[]);
        // Annotations constrain nothing.
        accepts(
            json!({"title": "t", "default": 3, "enum": [1, "a"]}),
            &["1", "\"a\""],
            &[],
        );
        for schema in [
            json!({"type": "integer", "enum": ["wrong"]}),
            json!({"type": "string", "const": 1}),
            json!({"const": 3, "enum": [1, 2]}),
            // Checked like the types of any schema.
            json!({"type": ["string", "string"], "enum": ["a"]}),
            json!({"type": "date", "const": "2026-01-01"}),
        ] {
            assert!(
                matches!(JsonGrammar::from_schema(&schema), Err(Error::Schema(_))),
                "{schema}"
            );
        }
    }

    #[test]
    fn item_counts_alone_describe_an_array() {
        let g = JsonGrammar::from_schema(&json!({"minItems": 1, "maxItems": 2})).unwrap();
        assert!(matches(&g, "[1, \"a\"]"));
        assert!(!matches(&g, "[]"));
        assert!(!prefix(&g, "[1, 2, "));
    }

    #[test]
    fn repeated_types_are_rejected() {
        // Each level would compile its items twice: 2^40 nodes.
        let mut schema = json!({"type": "string"});
        for _ in 0..40 {
            schema = json!({"type": ["array", "array"], "items": schema});
        }
        assert!(matches!(
            JsonGrammar::from_schema(&schema),
            Err(Error::Schema(_))
        ));
        assert!(JsonGrammar::from_schema(&json!({"type": ["array", "null"]})).is_ok());
    }
}
