//! Sampling settings that model cards recommend, for checkpoints whose
//! `generation_config.json` says nothing useful (SmolLM2, LFM2.5 and
//! Qwen3.5 ship no sampling settings: they would decode greedily, which makes
//! small models repeat themselves) or only covers one mode (Qwen3's are those
//! of its thinking mode).
//!
//! The table is `recommended_sampling.json`, next to this file: the npm
//! package carries the same values (`packages/webslm/src/recommended-sampling.ts`,
//! whose tests check that it matches this file). Resolution, the same on
//! both sides:
//!
//! 1. A repository the table lists (case-insensitive) uses its set, whatever
//!    `generation_config.json` says: the set is that checkpoint's model card.
//! 2. Otherwise a checkpoint whose `generation_config.json` does not ask for
//!    sampling uses the set of its `model_type`, when the table lists it
//!    (fine-tunes of the same families).
//! 3. Otherwise there is no recommendation: `generation_config.json`
//!    applies, else greedy decoding.
//!
//! Within a set, the `thinking` settings apply when the template's
//! `enable_thinking` is `true`, or unset for families that think by default
//! (Qwen3, LFM3); the `answer` settings otherwise. Callers keep the
//! settings a request sets, and a request for `temperature: 0` (greedy
//! decoding) uses none of these.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{GenerationConfig, SamplingParams};

/// The table, as committed.
pub const TABLE_JSON: &str = include_str!("recommended_sampling.json");

/// One set of sampling settings. Fields left out keep the engine's
/// defaults (no top-k, top-p 1, min-p 0, no penalty).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SamplingDefaults {
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
}

impl SamplingDefaults {
    /// These settings as sampler parameters (no seed).
    pub fn params(&self) -> SamplingParams {
        let mut params = SamplingParams::greedy();
        params.temperature = self.temperature;
        params.top_k = self.top_k.unwrap_or(0);
        params.top_p = self.top_p.unwrap_or(1.0);
        params.min_p = self.min_p.unwrap_or(0.0);
        params.repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        params.presence_penalty = self.presence_penalty.unwrap_or(0.0);
        params
    }
}

/// The settings of one model family.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SamplingSet {
    /// Whether the family reasons when `enable_thinking` is not set.
    #[serde(default)]
    pub thinks_by_default: bool,
    /// When the model answers directly.
    pub answer: SamplingDefaults,
    /// When it reasons first (the `answer` settings when absent).
    pub thinking: Option<SamplingDefaults>,
}

impl SamplingSet {
    /// The settings for a generation with these template variables.
    pub fn for_kwargs(&self, kwargs: &Map<String, Value>) -> &SamplingDefaults {
        let thinking = kwargs
            .get("enable_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(self.thinks_by_default);
        match (&self.thinking, thinking) {
            (Some(set), true) => set,
            _ => &self.answer,
        }
    }
}

/// `recommended_sampling.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SamplingTable {
    /// Sets by name.
    pub sets: HashMap<String, SamplingSet>,
    /// Repository id to set name.
    pub repos: HashMap<String, String>,
    /// `model_type` to set name.
    pub model_types: HashMap<String, String>,
}

impl SamplingTable {
    /// The committed table (`None` only if the file were invalid, which its
    /// test rules out).
    pub fn get() -> Option<&'static SamplingTable> {
        static TABLE: OnceLock<Option<SamplingTable>> = OnceLock::new();
        TABLE
            .get_or_init(|| serde_json::from_str(TABLE_JSON).ok())
            .as_ref()
    }

    /// The set for a checkpoint (see the module docs): `repo` is its Hub
    /// repository id, when it has one.
    pub fn lookup(
        &self,
        repo: Option<&str>,
        model_type: &str,
        config: &GenerationConfig,
    ) -> Option<&SamplingSet> {
        let by_repo = repo.and_then(|repo| {
            let repo = repo.split('@').next().unwrap_or(repo);
            self.repos
                .iter()
                .find(|(id, _)| id.eq_ignore_ascii_case(repo))
                .map(|(_, set)| set)
        });
        let name = match by_repo {
            Some(name) => name,
            None if config.do_sample != Some(true) => self.model_types.get(model_type)?,
            None => return None,
        };
        self.sets.get(name)
    }
}

/// The recommended sampling for a generation of a checkpoint (see the module
/// docs), or `None` to keep `generation_config.json`'s.
pub fn recommended_sampling(
    repo: Option<&str>,
    model_type: &str,
    config: &GenerationConfig,
    kwargs: &Map<String, Value>,
) -> Option<SamplingParams> {
    SamplingTable::get()?
        .lookup(repo, model_type, config)
        .map(|set| set.for_kwargs(kwargs).params())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kwargs(thinking: Option<bool>) -> Map<String, Value> {
        let mut map = Map::new();
        if let Some(t) = thinking {
            map.insert("enable_thinking".to_owned(), Value::Bool(t));
        }
        map
    }

    #[test]
    fn the_table_is_valid_and_complete() {
        let table = SamplingTable::get().expect("valid recommended_sampling.json");
        for (repo, set) in table.repos.iter().chain(&table.model_types) {
            assert!(table.sets.contains_key(set), "{repo} -> {set}");
        }
        for (name, set) in &table.sets {
            assert!(set.answer.temperature > 0.0, "{name}");
        }
    }

    #[test]
    fn curated_repositories_follow_their_cards() {
        let none = GenerationConfig::default();
        let lfm = recommended_sampling(Some("LiquidAI/LFM2.5-350M"), "lfm2", &none, &kwargs(None))
            .unwrap();
        assert_eq!(
            (lfm.temperature, lfm.top_k, lfm.repetition_penalty),
            (0.1, 50, 1.05)
        );
        // Case and revision do not matter.
        let smol = recommended_sampling(
            Some("huggingfacetb/smollm2-135m-instruct@main"),
            "llama",
            &none,
            &kwargs(None),
        )
        .unwrap();
        assert_eq!((smol.temperature, smol.top_p, smol.top_k), (0.2, 0.9, 0));
        // Qwen3 thinks by default; its card wins over generation_config.json.
        let qwen_config = GenerationConfig {
            do_sample: Some(true),
            temperature: Some(0.6),
            ..GenerationConfig::default()
        };
        let think = recommended_sampling(
            Some("Qwen/Qwen3-0.6B"),
            "qwen3",
            &qwen_config,
            &kwargs(None),
        )
        .unwrap();
        assert_eq!((think.temperature, think.top_p), (0.6, 0.95));
        let answer = recommended_sampling(
            Some("Qwen/Qwen3-0.6B"),
            "qwen3",
            &qwen_config,
            &kwargs(Some(false)),
        )
        .unwrap();
        assert_eq!(
            (answer.temperature, answer.top_p, answer.top_k),
            (0.7, 0.8, 20)
        );
        let qwen35 =
            recommended_sampling(Some("Qwen/Qwen3.5-0.8B"), "qwen3_5", &none, &kwargs(None))
                .unwrap();
        assert_eq!((qwen35.temperature, qwen35.presence_penalty), (0.7, 1.5));
    }

    #[test]
    fn families_apply_only_without_sampling_in_generation_config() {
        let none = GenerationConfig::default();
        let fine_tune =
            recommended_sampling(Some("someone/lfm2-tune"), "lfm2", &none, &kwargs(None));
        assert_eq!(fine_tune.map(|p| p.temperature), Some(0.1));
        let text = recommended_sampling(None, "qwen3_5_text", &none, &kwargs(Some(true)));
        assert_eq!(text.map(|p| p.temperature), Some(0.6));
        let sampling = GenerationConfig {
            do_sample: Some(true),
            ..GenerationConfig::default()
        };
        assert!(
            recommended_sampling(Some("someone/lfm2-tune"), "lfm2", &sampling, &kwargs(None))
                .is_none()
        );
        // Generic architectures get nothing.
        assert!(
            recommended_sampling(Some("someone/llama"), "llama", &none, &kwargs(None)).is_none()
        );
    }
}
