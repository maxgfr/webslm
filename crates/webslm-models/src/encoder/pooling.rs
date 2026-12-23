//! Sentence-transformers settings (`modules.json`, the pooling module's
//! `config.json`, `sentence_bert_config.json`) and the pooling and
//! normalization of token vectors into one embedding.

use serde_json::Value;
use webslm_core::{WeightSource, size::clamped, source::read_optional};

use crate::error::{ModelError, Result};

/// How the token vectors of a text become one vector (sentence-transformers'
/// `Pooling` modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pooling {
    /// The first token's vector (`[CLS]`).
    Cls,
    /// The mean of every token's vector, special tokens included.
    Mean,
    /// The largest value of each dimension.
    Max,
    /// The sum divided by the square root of the token count.
    MeanSqrtLen,
    /// The mean weighted by position (`1, 2, ..., n`).
    WeightedMean,
    /// The last token's vector.
    LastToken,
}

impl Pooling {
    /// Every mode, in the order sentence-transformers concatenates them.
    pub const ALL: [Self; 6] = [
        Self::Cls,
        Self::Max,
        Self::Mean,
        Self::MeanSqrtLen,
        Self::WeightedMean,
        Self::LastToken,
    ];

    /// The name sentence-transformers and webslm's options use: `"cls"`,
    /// `"mean"`, `"max"`, `"mean_sqrt_len_tokens"`, `"weightedmean"`,
    /// `"lasttoken"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cls => "cls",
            Self::Mean => "mean",
            Self::Max => "max",
            Self::MeanSqrtLen => "mean_sqrt_len_tokens",
            Self::WeightedMean => "weightedmean",
            Self::LastToken => "lasttoken",
        }
    }

    /// The legacy `pooling_mode_*` key of the pooling module's
    /// `config.json`.
    fn legacy_key(self) -> &'static str {
        match self {
            Self::Cls => "pooling_mode_cls_token",
            Self::Mean => "pooling_mode_mean_tokens",
            Self::Max => "pooling_mode_max_tokens",
            Self::MeanSqrtLen => "pooling_mode_mean_sqrt_len_tokens",
            Self::WeightedMean => "pooling_mode_weightedmean_tokens",
            Self::LastToken => "pooling_mode_lasttoken",
        }
    }

    /// Pools `rows` token vectors of width `dim` (row-major) into `out`
    /// (`dim` values), accumulating in f64.
    pub fn apply(self, hidden: &[f32], dim: usize, out: &mut [f32]) {
        let rows = hidden.len() / dim.max(1);
        if rows == 0 {
            out.fill(0.0);
            return;
        }
        let row = |i: usize| &hidden[i * dim..(i + 1) * dim];
        match self {
            Self::Cls => out.copy_from_slice(row(0)),
            Self::LastToken => out.copy_from_slice(row(rows - 1)),
            Self::Max => {
                out.copy_from_slice(row(0));
                for i in 1..rows {
                    for (o, &v) in out.iter_mut().zip(row(i)) {
                        *o = o.max(v);
                    }
                }
            }
            Self::Mean | Self::MeanSqrtLen | Self::WeightedMean => {
                let mut sum = vec![0f64; dim];
                let mut total = 0f64;
                for i in 0..rows {
                    let w = if self == Self::WeightedMean {
                        (i + 1) as f64
                    } else {
                        1.0
                    };
                    total += w;
                    for (s, &v) in sum.iter_mut().zip(row(i)) {
                        *s += w * f64::from(v);
                    }
                }
                let denominator = match self {
                    Self::MeanSqrtLen => total.sqrt(),
                    _ => total,
                };
                for (o, s) in out.iter_mut().zip(sum) {
                    *o = (s / denominator) as f32;
                }
            }
        }
    }
}

impl std::fmt::Display for Pooling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Pooling {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cls" => Ok(Self::Cls),
            "mean" => Ok(Self::Mean),
            "max" => Ok(Self::Max),
            "mean_sqrt_len_tokens" | "mean_sqrt_len" => Ok(Self::MeanSqrtLen),
            "weightedmean" | "weighted_mean" => Ok(Self::WeightedMean),
            "lasttoken" | "last_token" | "last" => Ok(Self::LastToken),
            other => Err(format!(
                "pooling `{other}` (expected cls, mean, max, mean_sqrt_len_tokens, weightedmean or lasttoken)"
            )),
        }
    }
}

/// Divides `v` by its L2 norm (at least `1e-12`, like PyTorch's
/// `F.normalize`).
pub fn normalize(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    let norm = norm.max(1e-12) as f32;
    for x in v {
        *x /= norm;
    }
}

/// What a sentence-transformers repository says about its embeddings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentenceConfig {
    /// Pooling modes, concatenated in this order (usually one).
    pub pooling: Vec<Pooling>,
    /// Whether embeddings are divided by their L2 norm (a `Normalize`
    /// module).
    pub normalize: bool,
    /// `max_seq_length` of `sentence_bert_config.json`.
    pub max_seq_length: Option<usize>,
    /// Whether the repository is a sentence-transformers model
    /// (`modules.json`); otherwise the defaults sentence-transformers uses
    /// for a plain checkpoint apply (mean pooling, no normalization).
    pub sentence_transformers: bool,
}

impl Default for SentenceConfig {
    fn default() -> Self {
        Self {
            pooling: vec![Pooling::Mean],
            normalize: false,
            max_seq_length: None,
            sentence_transformers: false,
        }
    }
}

fn invalid(file: &str, reason: impl Into<String>) -> ModelError {
    webslm_core::Error::InvalidFile {
        file: file.to_owned(),
        reason: reason.into(),
    }
    .into()
}

async fn read_json<S: WeightSource>(source: &S, file: &str) -> Result<Option<Value>> {
    match read_optional(source, file).await? {
        Some(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| invalid(file, e.to_string())),
        None => Ok(None),
    }
}

/// The sentence-transformers module types webslm runs (the transformer
/// itself, or a static embedding table, then pooling and normalization).
const MODULE_TYPES: &[&str] = &["Transformer", "StaticEmbedding", "Pooling", "Normalize"];

impl SentenceConfig {
    /// Reads `modules.json`, the pooling module's `config.json` and
    /// `sentence_bert_config.json` from `source`. Without `modules.json`,
    /// the defaults (mean pooling, no normalization).
    pub async fn read<S: WeightSource>(source: &S) -> Result<Self> {
        let mut config = Self::default();
        if let Some(Value::Number(n)) = read_json(source, "sentence_bert_config.json")
            .await?
            .as_ref()
            .and_then(|c| c.get("max_seq_length"))
        {
            config.max_seq_length = n.as_u64().map(clamped);
        }
        let Some(modules) = read_json(source, "modules.json").await? else {
            return Ok(config);
        };
        let modules = modules
            .as_array()
            .ok_or_else(|| invalid("modules.json", "expected an array"))?;
        config.sentence_transformers = true;
        for module in modules {
            let kind = module.get("type").and_then(Value::as_str).unwrap_or("");
            let short = kind.rsplit('.').next().unwrap_or(kind);
            if !MODULE_TYPES.contains(&short) {
                return Err(ModelError::UnsupportedArchitecture(format!(
                    "sentence-transformers module `{kind}`"
                )));
            }
            match short {
                "Normalize" => config.normalize = true,
                "Pooling" => {
                    let path = module.get("path").and_then(Value::as_str).unwrap_or("");
                    let file = if path.is_empty() {
                        "config.json".to_owned()
                    } else {
                        format!("{}/config.json", path.trim_end_matches('/'))
                    };
                    let pooling = read_json(source, &file)
                        .await?
                        .ok_or_else(|| invalid(&file, "missing"))?;
                    config.pooling = parse_pooling(&pooling).map_err(|e| invalid(&file, e))?;
                }
                _ => {}
            }
        }
        Ok(config)
    }
}

/// The pooling modes of a pooling module's `config.json`: `pooling_mode`
/// (a name or a list of names) or the legacy `pooling_mode_*` flags.
pub fn parse_pooling(config: &Value) -> std::result::Result<Vec<Pooling>, String> {
    let modes = match config.get("pooling_mode") {
        Some(Value::String(mode)) => vec![mode.parse()?],
        Some(Value::Array(modes)) => modes
            .iter()
            .map(|m| m.as_str().ok_or("pooling_mode: expected names")?.parse())
            .collect::<std::result::Result<Vec<_>, String>>()?,
        Some(other) => return Err(format!("pooling_mode: unexpected {other}")),
        None => Pooling::ALL
            .into_iter()
            .filter(|p| config.get(p.legacy_key()).and_then(Value::as_bool) == Some(true))
            .collect(),
    };
    if modes.is_empty() {
        return Err("no pooling mode".to_owned());
    }
    Ok(modes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_core::FilesSource;

    #[test]
    fn pooling_modes() {
        // Two tokens of width 2.
        let hidden = [1.0, 4.0, 3.0, -2.0];
        let mut out = [0.0; 2];
        Pooling::Cls.apply(&hidden, 2, &mut out);
        assert_eq!(out, [1.0, 4.0]);
        Pooling::LastToken.apply(&hidden, 2, &mut out);
        assert_eq!(out, [3.0, -2.0]);
        Pooling::Mean.apply(&hidden, 2, &mut out);
        assert_eq!(out, [2.0, 1.0]);
        Pooling::Max.apply(&hidden, 2, &mut out);
        assert_eq!(out, [3.0, 4.0]);
        Pooling::MeanSqrtLen.apply(&hidden, 2, &mut out);
        assert_eq!(
            out,
            [(4.0 / 2f64.sqrt()) as f32, (2.0 / 2f64.sqrt()) as f32]
        );
        // Weights 1 and 2: (1 + 6) / 3, (4 - 4) / 3.
        Pooling::WeightedMean.apply(&hidden, 2, &mut out);
        assert_eq!(out, [(7.0f64 / 3.0) as f32, 0.0]);
        Pooling::Mean.apply(&[], 2, &mut out);
        assert_eq!(out, [0.0, 0.0]);

        let mut v = [3.0, 4.0];
        normalize(&mut v);
        assert_eq!(v, [0.6, 0.8]);
        let mut zero = [0.0, 0.0];
        normalize(&mut zero);
        assert_eq!(zero, [0.0, 0.0]);

        for mode in Pooling::ALL {
            assert_eq!(mode.as_str().parse::<Pooling>(), Ok(mode));
        }
        assert!("median".parse::<Pooling>().is_err());
    }

    #[test]
    fn pooling_configs() {
        let legacy = serde_json::json!({
            "word_embedding_dimension": 384,
            "pooling_mode_cls_token": false,
            "pooling_mode_mean_tokens": true,
            "pooling_mode_max_tokens": false,
        });
        assert_eq!(parse_pooling(&legacy), Ok(vec![Pooling::Mean]));
        let both = serde_json::json!({
            "pooling_mode_mean_tokens": true,
            "pooling_mode_cls_token": true,
        });
        assert_eq!(parse_pooling(&both), Ok(vec![Pooling::Cls, Pooling::Mean]));
        let named = serde_json::json!({"embedding_dimension": 8, "pooling_mode": "lasttoken"});
        assert_eq!(parse_pooling(&named), Ok(vec![Pooling::LastToken]));
        let list = serde_json::json!({"pooling_mode": ["max", "cls"]});
        assert_eq!(parse_pooling(&list), Ok(vec![Pooling::Max, Pooling::Cls]));
        assert!(parse_pooling(&serde_json::json!({})).is_err());
    }

    #[test]
    fn reads_sentence_transformers_files() {
        let mut files = FilesSource::new();
        files.insert(
            "modules.json",
            r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},
                {"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},
                {"idx":2,"name":"2","path":"2_Normalize","type":"sentence_transformers.models.Normalize"}]"#,
        );
        files.insert(
            "1_Pooling/config.json",
            r#"{"word_embedding_dimension": 4, "pooling_mode_cls_token": true}"#,
        );
        files.insert("sentence_bert_config.json", r#"{"max_seq_length": 256}"#);
        let config = pollster::block_on(SentenceConfig::read(&files)).unwrap();
        assert_eq!(
            config,
            SentenceConfig {
                pooling: vec![Pooling::Cls],
                normalize: true,
                max_seq_length: Some(256),
                sentence_transformers: true,
            }
        );

        // A plain checkpoint: sentence-transformers' defaults.
        let plain = pollster::block_on(SentenceConfig::read(&FilesSource::new())).unwrap();
        assert_eq!(plain, SentenceConfig::default());

        // A module webslm does not run (a dense projection) is refused.
        let mut dense = FilesSource::new();
        dense.insert(
            "modules.json",
            r#"[{"path":"","type":"sentence_transformers.models.Transformer"},
                {"path":"2_Dense","type":"sentence_transformers.models.Dense"}]"#,
        );
        assert!(pollster::block_on(SentenceConfig::read(&dense)).is_err());
    }
}
