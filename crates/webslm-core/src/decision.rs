//! Normalizes a split ModernBERT decision checkpoint into the usual
//! config/tokenizer layout. The layout is detected by metadata files, not
//! repository names. The standard System One template for older checkpoints
//! without one follows llama.cpp's conversion/bert.py (MIT).

use std::ops::Range;

use serde_json::{Map, Value, json};

use crate::error::{Error, Result};
use crate::source::{WeightSource, read_optional};

pub const ENCODER_CONFIG: &str = "encoder/config.json";
pub const DECISION_CONFIGS: [&str; 2] = ["rl_agent_config.json", "julia_config.json"];
pub const NESTED_FILES: &[&str] = &[
    ENCODER_CONFIG,
    "rl_agent_config.json",
    "julia_config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
];

pub fn is_decision_listing(names: &[String]) -> bool {
    let has = |name: &str| names.iter().any(|n| n == name);
    has(ENCODER_CONFIG)
        && DECISION_CONFIGS.iter().any(|name| has(name))
        && has("tokenizer/tokenizer.json")
        && has("tokenizer/tokenizer_config.json")
}

/// Parses a JSON object (the metadata files are, and get keys added).
fn parse(file: &str, bytes: &[u8]) -> Result<Value> {
    serde_json::from_slice::<Map<String, Value>>(bytes)
        .map(Value::Object)
        .map_err(|e| Error::InvalidFile {
            file: file.into(),
            reason: e.to_string(),
        })
}

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidFile {
        file: "decision metadata".into(),
        reason: reason.into(),
    }
}

#[derive(Debug)]
struct Normalized {
    config: Vec<u8>,
    tokenizer_config: Vec<u8>,
}

/// A standard source or a split-format decision checkpoint.
#[derive(Debug)]
pub struct DecisionSource<S> {
    inner: S,
    normalized: Option<Normalized>,
}

impl<S: WeightSource> DecisionSource<S> {
    pub async fn open(inner: S) -> Result<Self> {
        // A normalized source can be wrapped again by a direct Rust loader.
        let root = read_optional(&inner, "config.json")
            .await?
            .and_then(|data| serde_json::from_slice::<Value>(&data).ok());
        // The listing avoids probing optional files in ordinary checkpoints.
        let listed = inner.list().await?;
        let no_split_metadata = listed.as_ref().is_some_and(|names| {
            !DECISION_CONFIGS
                .iter()
                .any(|file| names.iter().any(|name| name == file))
        });
        let normalized =
            if no_split_metadata || root.as_ref().and_then(|v| v.get("decision")).is_some() {
                None
            } else {
                normalize(&inner).await?
            };
        Ok(Self { inner, normalized })
    }

    pub fn is_split(&self) -> bool {
        self.normalized.is_some()
    }
}

async fn normalize<S: WeightSource>(source: &S) -> Result<Option<Normalized>> {
    let mut layout = None;
    for file in DECISION_CONFIGS {
        if let Some(data) = read_optional(source, file).await? {
            layout = Some((file, parse(file, &data)?));
            break;
        }
    }
    let Some((file, decision)) = layout else {
        return Ok(None);
    };
    let Some(encoder_data) = read_optional(source, ENCODER_CONFIG).await? else {
        return Ok(None);
    };
    let mut encoder = parse(ENCODER_CONFIG, &encoder_data)?;
    if encoder.get("model_type").and_then(Value::as_str) != Some("modernbert") {
        return Err(invalid("decision layout requires a ModernBERT encoder"));
    }
    let block_count = decision
        .get("head_layers")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("no head_layers"))?;
    let mut temperatures = Map::new();
    if let Some(values) = decision.get("temperature").and_then(Value::as_array) {
        for (kind, value) in ["choice", "score", "noul"].into_iter().zip(values) {
            temperatures.insert(kind.into(), value.clone());
        }
    }
    if let Some(values) = decision
        .get("temperature_by_options")
        .and_then(Value::as_object)
    {
        for (key, value) in values {
            temperatures.insert(
                key.replace(':', ".")
                    .replace('-', "_")
                    .trim_end_matches('+')
                    .into(),
                value.clone(),
            );
        }
    }
    encoder["decision"] = json!({
        "block_count": block_count,
        "max_head_tokens": decision.get("head_max_len").and_then(Value::as_u64).unwrap_or(256),
        "temperatures": temperatures,
    });
    let tokenizer_file = "tokenizer/tokenizer_config.json";
    let mut tokenizer_config = parse(tokenizer_file, &source.read(tokenizer_file, None).await?)?;
    if let Some(limit) = decision.get("max_len").and_then(Value::as_u64) {
        tokenizer_config["model_max_length"] = limit.into();
    }
    let has_template = tokenizer_config.get("systemone_template").is_some()
        || tokenizer_config
            .get("chat_template")
            .and_then(Value::as_array)
            .is_some_and(|entries| {
                entries
                    .iter()
                    .any(|e| e.get("name").and_then(Value::as_str) == Some("systemone"))
            });
    if !has_template {
        // Older split layouts declare their special tokens but do not ship a
        // Jinja template. Build the standard format from that declaration.
        let token = |name: &str| -> Result<&str> {
            tokenizer_config
                .get(name)
                .and_then(|v| v.as_str().or_else(|| v.get("content")?.as_str()))
                .ok_or_else(|| invalid(format!("missing {name}")))
        };
        let cls = token("cls_token")?;
        let sep = token("sep_token")?;
        let mask = token("mask_token")?;
        let option = if file == "julia_config.json" {
            "{% if o.description %}{{ o.description }}{% else %}{{ o.key }}{% endif %}"
        } else {
            "{% if type == 'choice' %}{{ o.key }}{% if o.description %}: {{ o.description }}{% endif %}{% elif type == 'score' %}level {{ o.key }}: {{ o.description }}{% else %}{{ o.key }}: {% if o.description %}{{ o.description }}{% elif o.key == 'true' %}yes, the statement holds{% else %}no, the statement does not hold{% endif %}{% endif %}"
        };
        // Quote special tokens as literal Jinja strings rather than letting
        // a token containing braces alter the template.
        tokenizer_config["systemone_template"] = format!(
            "{{{{ {cls:?} }}}}{{{{ type }}}} question: {{{{ instructions }}}}{{{{ {sep:?} }}}}{{% for o in options %}}{{{{ {mask:?} }}}} {option}{{% endfor %}}{{{{ {sep:?} }}}}{{{{ state }}}}{{{{ {sep:?} }}}}"
        ).into();
    }
    let config = serde_json::to_vec(&encoder).map_err(|e| invalid(e.to_string()))?;
    let tokenizer_config =
        serde_json::to_vec(&tokenizer_config).map_err(|e| invalid(e.to_string()))?;
    Ok(Some(Normalized {
        config,
        tokenizer_config,
    }))
}

impl<S: WeightSource> WeightSource for DecisionSource<S> {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        let Some(data) = &self.normalized else {
            return self.inner.read(file, range).await;
        };
        let bytes = match file {
            "config.json" => &data.config,
            "tokenizer_config.json" => &data.tokenizer_config,
            "tokenizer.json" => return self.inner.read("tokenizer/tokenizer.json", range).await,
            _ => return self.inner.read(file, range).await,
        };
        match range {
            None => Ok(bytes.clone()),
            Some(r) => {
                let slice = usize::try_from(r.start)
                    .ok()
                    .zip(usize::try_from(r.end).ok())
                    .and_then(|(start, end)| bytes.get(start..end));
                slice.map(<[u8]>::to_vec).ok_or_else(|| Error::Read {
                    file: file.into(),
                    reason: "range outside normalized metadata".into(),
                })
            }
        }
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        self.inner.list().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FilesSource;
    use pollster::block_on;

    #[test]
    fn normalizes_split_metadata_and_tokenizer() {
        let mut source = FilesSource::new();
        for (file, json) in [
            ("config.json", json!({"model_family": "decision"})),
            (
                ENCODER_CONFIG,
                json!({"model_type":"modernbert","num_hidden_layers":2}),
            ),
            (
                "rl_agent_config.json",
                json!({"head_layers":3,"temperature":[1.0,2.0,3.0],"temperature_by_options":{"choice:3-5": 4.0}}),
            ),
            (
                "tokenizer/tokenizer_config.json",
                json!({"cls_token":"[CLS]","sep_token":"[SEP]","mask_token":"[MASK]"}),
            ),
            ("tokenizer/tokenizer.json", json!({"test":true})),
        ] {
            source.insert(file, serde_json::to_vec(&json).unwrap());
        }
        block_on(async {
            let normalized = DecisionSource::open(source).await.unwrap();
            assert!(normalized.is_split());
            let config = parse(
                "config.json",
                &normalized.read("config.json", None).await.unwrap(),
            )
            .unwrap();
            assert_eq!(config["model_type"], "modernbert");
            assert_eq!(config["decision"]["block_count"], 3);
            assert_eq!(config["decision"]["temperatures"]["choice.3_5"], 4.0);
            assert_eq!(
                normalized.read("tokenizer.json", None).await.unwrap(),
                b"{\"test\":true}"
            );
            let tokenizer = parse(
                "tokenizer_config.json",
                &normalized
                    .read("tokenizer_config.json", None)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let template = crate::chat::ChatTemplate::new(
                tokenizer["systemone_template"].as_str().unwrap(),
                Default::default(),
            )
            .unwrap();
            let render = crate::chat::RenderOptions {
                kwargs:
                    json!({"type":"choice","instructions":"q","state":"s","options":[{"key":"a"}]})
                        .as_object()
                        .unwrap()
                        .clone(),
                ..Default::default()
            };
            assert_eq!(
                template.render(&[], &render).unwrap(),
                "[CLS]choice question: q[SEP][MASK] a[SEP]s[SEP]"
            );
        });
    }

    #[test]
    fn metadata_that_is_not_an_object_is_refused() {
        for bad in ["tokenizer/tokenizer_config.json", ENCODER_CONFIG] {
            let mut source = FilesSource::new();
            for (file, json) in [
                (ENCODER_CONFIG, json!({"model_type": "modernbert"})),
                (
                    "rl_agent_config.json",
                    json!({"head_layers": 1, "max_len": 64}),
                ),
                (
                    "tokenizer/tokenizer_config.json",
                    json!({"cls_token": "c", "sep_token": "s", "mask_token": "m"}),
                ),
                ("tokenizer/tokenizer.json", json!({})),
            ] {
                source.insert(file, serde_json::to_vec(&json).unwrap());
            }
            assert!(block_on(DecisionSource::open(source.clone())).is_ok());
            source.insert(bad, b"[]".to_vec());
            assert!(
                matches!(
                    block_on(DecisionSource::open(source)),
                    Err(Error::InvalidFile { .. })
                ),
                "{bad}"
            );
        }
    }
}
