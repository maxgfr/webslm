//! Typed decisions from calibrated option scores or explicit causal-LM scoring.

use std::collections::BTreeMap;
use std::rc::Rc;

use serde::{Deserialize, Serialize};
use webslm_core::{ModelConfig, chat::ChatMessage};
use webslm_ops::Backend;

use crate::{LanguageModel, ModelError, Result, Session};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionType {
    Choice,
    Score,
    Noul,
}

impl QuestionType {
    pub const ALL: [Self; 3] = [Self::Choice, Self::Score, Self::Noul];

    pub fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecisionQuestion {
    #[serde(rename = "type")]
    pub kind: QuestionType,
    pub question: String,
    #[serde(default)]
    pub options: Vec<String>,
}

impl DecisionQuestion {
    /// Noul always orders false before true.
    pub fn choices(&self) -> Result<Vec<String>> {
        if self.question.trim().is_empty() {
            return Err(invalid("a question must not be empty"));
        }
        if self.kind == QuestionType::Noul {
            if !self.options.is_empty() {
                return Err(invalid("noul takes no options"));
            }
            return Ok(vec!["false".into(), "true".into()]);
        }
        if !(2..=255).contains(&self.options.len())
            || self.options.iter().any(|s| s.trim().is_empty())
        {
            return Err(invalid(
                "a choice or score needs 2 to 255 non-empty options",
            ));
        }
        let unique: std::collections::HashSet<_> = self.options.iter().collect();
        if unique.len() != self.options.len() {
            return Err(invalid("options must be distinct"));
        }
        Ok(self.options.clone())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecisionRequest {
    pub state: String,
    pub questions: Vec<DecisionQuestion>,
}

impl DecisionRequest {
    pub fn validate(&self) -> Result<()> {
        if self.questions.is_empty() {
            return Err(invalid("questions must not be empty"));
        }
        for question in &self.questions {
            question.choices()?;
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecisionMode {
    #[default]
    Head,
    LmScoring,
}

#[derive(Debug, Default, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreReduction {
    #[default]
    Sum,
    Mean,
}

#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default)]
pub struct DecisionOptions {
    pub mode: DecisionMode,
    pub reduction: ScoreReduction,
}

pub type Temperatures = BTreeMap<String, f64>;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DecisionInfo {
    pub kind: &'static str,
    pub types: [QuestionType; 3],
    pub temperatures: Temperatures,
}

impl DecisionInfo {
    pub fn lm_scoring(config: &ModelConfig) -> Self {
        Self {
            kind: "lm-scoring",
            types: QuestionType::ALL,
            temperatures: lm_scoring_temperatures(config).unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DecisionResult {
    #[serde(rename = "type")]
    pub kind: QuestionType,
    pub probs: Vec<f32>,
    pub calibrated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_true: Option<f32>,
}

pub(crate) fn invalid(message: impl Into<String>) -> ModelError {
    ModelError::InvalidDecision(message.into())
}

fn bucket_bounds(bucket: &str) -> Option<(usize, usize)> {
    let (lo, hi) = if let Some((lo, hi)) = bucket.split_once('_') {
        (lo.parse::<usize>().ok()?, hi.parse::<usize>().ok()?)
    } else {
        let lo = bucket.parse::<usize>().ok()?;
        // The two-option bucket is exact; another single lower bound
        // denotes an open-ended bucket.
        (lo, if lo == 2 { 2 } else { usize::MAX })
    };
    (lo >= 2 && lo <= hi).then_some((lo, hi))
}

/// Choose the most specific declared range. A bare type is the fallback;
/// keys use inclusive bounds (e.g. choice.3_5), with a single lower bound
/// for the last open-ended bucket. A bare type, then 1, is the default.
fn temperature(kind: QuestionType, count: usize, temperatures: &Temperatures) -> Option<f64> {
    let prefix = format!("{}.", kind.name());
    temperatures
        .iter()
        .filter_map(|(key, &value)| {
            let bucket = key.strip_prefix(&prefix)?;
            let (lo, hi) = bucket_bounds(bucket)?;
            (lo <= count && count <= hi).then_some((lo, hi, value))
        })
        .max_by_key(|(lo, hi, _)| (*lo, usize::MAX - hi))
        .map(|(_, _, v)| v)
        .or_else(|| temperatures.get(kind.name()).copied())
}

pub(crate) fn validate_temperatures(values: &Temperatures) -> Result<()> {
    for (key, &value) in values {
        let (kind, bucket) = key
            .split_once('.')
            .map_or((key.as_str(), None), |(kind, bucket)| (kind, Some(bucket)));
        if !value.is_finite()
            || value <= 0.0
            || !QuestionType::ALL.iter().any(|t| t.name() == kind)
            || bucket.is_some_and(|bucket| bucket_bounds(bucket).is_none())
        {
            return Err(ModelError::Weights(format!(
                "invalid decision temperature {key}"
            )));
        }
    }
    Ok(())
}

/// Only temperatures explicitly fitted for the generic continuation-scoring
/// mode apply to it. A temperature from a different trained head or prompt
/// format would not make generic LM probabilities calibrated.
pub(crate) fn lm_scoring_temperatures(config: &ModelConfig) -> Result<Temperatures> {
    let Some(value) = config
        .get("decision")
        .filter(|d| d.get("kind").and_then(serde_json::Value::as_str) == Some("lm-scoring"))
        .and_then(|d| d.get("temperatures"))
    else {
        return Ok(Temperatures::new());
    };
    let temperatures: Temperatures = serde_json::from_value(value.clone())
        .map_err(|e| ModelError::Weights(format!("invalid LM scoring temperatures: {e}")))?;
    validate_temperatures(&temperatures)?;
    Ok(temperatures)
}

/// The shared output convention, with a stable softmax and first-index
/// tie breaking. Score levels are zero-based; noul is probability of true.
pub fn readout(
    kind: QuestionType,
    scores: &[f64],
    temperatures: &Temperatures,
) -> Result<DecisionResult> {
    if scores.len() < 2
        || (kind == QuestionType::Noul && scores.len() != 2)
        || scores.iter().any(|s| !s.is_finite())
    {
        return Err(invalid("invalid option scores"));
    }
    validate_temperatures(temperatures)?;
    let temperature = temperature(kind, scores.len(), temperatures);
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<_> = scores
        .iter()
        .map(|&s| ((s - max) / temperature.unwrap_or(1.0)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let uniform = 1.0 / scores.len() as f64;
    let mut result = DecisionResult {
        kind,
        probs: weights.iter().map(|w| (w / sum) as f32).collect(),
        calibrated: temperature.is_some(),
        choice: None,
        confidence: None,
        expected: None,
        p_true: None,
    };
    match kind {
        QuestionType::Choice => {
            result.choice = Some(best);
            result.confidence =
                Some(((weights[best] / sum - uniform) / (1.0 - uniform)).max(0.0) as f32);
        }
        QuestionType::Score => {
            result.expected = Some(
                weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| i as f64 * w / sum)
                    .sum::<f64>() as f32,
            )
        }
        QuestionType::Noul => result.p_true = Some(result.probs[1]),
    }
    Ok(result)
}

/// The explicit fallback for any causal LM. A private session keeps the
/// caller's conversations untouched and shares the prefix for each option.
pub async fn decide_lm<B: Backend>(
    model: Rc<LanguageModel<B>>,
    request: &DecisionRequest,
    options: &DecisionOptions,
) -> Result<Vec<DecisionResult>> {
    if options.mode != DecisionMode::LmScoring {
        return Err(invalid(
            "this model has no decision head; opt in to lm-scoring",
        ));
    }
    request.validate()?;
    let temperatures = lm_scoring_temperatures(&model.config)?;
    let mut session = Session::new(Rc::clone(&model))?;
    let mut results = Vec::with_capacity(request.questions.len());
    for question in &request.questions {
        let choices = question.choices()?;
        let prompt = format!(
            "State: {}\n{} question: {}\nOptions: {}\nAnswer with one option.",
            request.state,
            question.kind.name(),
            question.question,
            serde_json::to_string(&choices).map_err(|e| invalid(e.to_string()))?
        );
        let (prompt, special) = if model.chat_template.is_some() {
            (
                model.render_chat(&[ChatMessage::user(prompt)], &Default::default())?,
                false,
            )
        } else {
            (format!("{prompt}\nAnswer:"), true)
        };
        let prefix = model.tokenizer.encode(&prompt, special)?;
        let continuations = choices
            .iter()
            .map(|option| model.tokenizer.encode(&format!(" {option}"), false))
            .collect::<webslm_core::Result<Vec<_>>>()?;
        if continuations.iter().any(Vec::is_empty) {
            return Err(invalid("an option has no tokens"));
        }
        let scores = session.score_continuations(&prefix, &continuations).await?;
        let scores: Vec<_> = scores
            .iter()
            .map(|scores| {
                let sum = scores.iter().map(|&s| f64::from(s)).sum::<f64>();
                match options.reduction {
                    ScoreReduction::Sum => sum,
                    ScoreReduction::Mean => sum / scores.len() as f64,
                }
            })
            .collect();
        results.push(readout(question.kind, &scores, &temperatures)?);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_readouts_and_calibration_buckets() {
        let table = Temperatures::from([
            ("choice".into(), 2.0),
            ("choice.3_5".into(), 4.0),
            ("choice.11".into(), 5.0),
        ]);
        let out = readout(QuestionType::Choice, &[10000.0, 10004.0, 10000.0], &table).unwrap();
        assert_eq!(out.choice, Some(1));
        assert!(out.calibrated);
        assert!((out.probs[1] - (1.0 / (1.0 + 2.0 * (-1.0f32).exp()))).abs() < 1e-6);
        assert_eq!(temperature(QuestionType::Choice, 12, &table), Some(5.0));
        let out = readout(QuestionType::Score, &[1.0, 1.0, 1.0], &Temperatures::new()).unwrap();
        assert_eq!(out.expected, Some(1.0));
        assert!(!out.calibrated);
        assert_eq!(
            readout(QuestionType::Noul, &[0.0, 0.0], &Temperatures::new())
                .unwrap()
                .p_true,
            Some(0.5)
        );
        assert!(readout(QuestionType::Choice, &[f64::NAN, 0.0], &table).is_err());
    }

    #[test]
    fn only_explicit_lm_scoring_calibration_is_used() {
        let config = ModelConfig::from_slice(br#"{"model_type":"llama","decision":{"kind":"lm-scoring","temperatures":{"choice":2.0}}}"#).unwrap();
        let temperatures = lm_scoring_temperatures(&config).unwrap();
        assert_eq!(temperatures["choice"], 2.0);
        assert!(
            readout(QuestionType::Choice, &[0.0, 1.0], &temperatures)
                .unwrap()
                .calibrated
        );
        let config = ModelConfig::from_slice(
            br#"{"model_type":"llama","decision":{"kind":"head","temperatures":{"choice":2.0}}}"#,
        )
        .unwrap();
        assert!(lm_scoring_temperatures(&config).unwrap().is_empty());
    }

    #[test]
    fn rejects_invalid_questions() {
        let request: DecisionRequest = serde_json::from_str(
            r#"{"state":"a","questions":[{"type":"choice","question":"x","options":["a","a"]}]}"#,
        )
        .unwrap();
        assert!(request.validate().is_err());
    }
}
