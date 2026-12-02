//! Opt-in KV eviction for full-attention layers.
//!
//! Past a budget of positions, a full-attention layer's KV cache drops
//! entries instead of growing: it keeps the first positions (attention
//! sinks, StreamingLLM, arXiv 2309.17453), the most recent ones, and fills
//! the rest of the budget with the keys a query-agnostic score ranks
//! highest. The score is KeyDiff's (arXiv 2504.15364): keys whose
//! direction is closest to their head's mean key are dropped first, since
//! they add little that the others do not already give. It needs no query
//! and no attention matrix, so it runs with the fused attention kernels,
//! and it is computed per KV head (heads keep different positions).
//!
//! Sliding-window layers keep their ring buffers and recurrent layers their
//! fixed-size states. Eviction is deterministic (ties keep the earlier
//! position) and only happens between forward passes, a step of positions
//! at a time ([`KvEviction::step`]), so its cost is spread over many tokens.
//! Kept keys stay rotated at their original positions; new positions keep
//! counting from the sequence length.
//!
//! Eviction trades quality for memory: positions dropped are gone for every
//! later query, so answers that need a detail from the middle of a long
//! prompt may lose it, more so when the question comes after the document
//! than before it.

use crate::error::{ModelError, Result};

/// How evicted positions are chosen. Only one scorer exists today; the
/// enum keeps the policy open to others (Expected Attention, arXiv
/// 2510.00636, needs query statistics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum KvScorer {
    /// KeyDiff: drop the keys most similar (cosine) to their head's mean
    /// key ([`webslm_ops::Backend::kv_key_similarity`]).
    #[default]
    KeyDiff,
}

impl KvScorer {
    /// `"keydiff"`, as [`str::parse`] reads it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::KeyDiff => "keydiff",
        }
    }
}

impl std::str::FromStr for KvScorer {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "keydiff" => Ok(Self::KeyDiff),
            other => Err(format!("KV eviction scorer `{other}` (expected keydiff)")),
        }
    }
}

/// An eviction policy for the full-attention layers (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvEviction {
    /// Most positions a full-attention layer holds.
    pub budget: usize,
    /// First positions always kept (attention sinks).
    pub sinks: usize,
    /// Most recent positions always kept.
    pub recent: usize,
    /// Positions dropped at once when the budget is reached: the cache
    /// goes down to `budget - step` positions, then fills up again.
    pub step: usize,
    /// How the other positions are ranked.
    pub scorer: KvScorer,
}

/// Smallest budget [`KvEviction::new`] accepts.
pub const MIN_KV_BUDGET: usize = 16;

impl KvEviction {
    /// A policy holding at most `budget` positions: 4 sinks, a recent
    /// window of a quarter of the budget, an eighth of the budget dropped
    /// at a time, KeyDiff for the rest.
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            sinks: 4.min(budget / 8),
            recent: budget / 4,
            step: (budget / 8).max(1),
            scorer: KvScorer::KeyDiff,
        }
    }

    /// Checks that the kept parts fit the budget after an eviction.
    pub fn validate(&self) -> Result<()> {
        if self.budget < MIN_KV_BUDGET
            || self.step == 0
            || self.sinks + self.recent + self.step >= self.budget
        {
            return Err(ModelError::State(format!(
                "invalid KV eviction policy: a budget of {} positions (at least {MIN_KV_BUDGET}) must exceed sinks ({}) + recent window ({}) + step ({}), and the step must be positive",
                self.budget, self.sinks, self.recent, self.step
            )));
        }
        Ok(())
    }

    /// Positions a cache keeps after an eviction.
    pub fn target(&self) -> usize {
        self.budget - self.step
    }

    /// The positions to keep in a cache of `len` positions with `scores`
    /// (`[heads, len]`, higher means more redundant, KeyDiff's cosine
    /// similarity), for every head: `heads` runs of `keep` increasing
    /// indices, `keep = min(len, target)`. Keeps the sinks and the recent
    /// window, then the lowest scores in between (ties: the earlier
    /// position; NaN scores are dropped first).
    pub fn select(&self, scores: &[f32], heads: usize, len: usize, keep: usize) -> Vec<u32> {
        let keep = keep.min(len);
        let mut rows = Vec::with_capacity(heads * keep);
        let sinks = self.sinks.min(keep);
        let recent = self.recent.min(keep - sinks);
        let middle = keep - sinks - recent;
        for head in 0..heads {
            let head_scores = &scores[head * len..][..len];
            let mut candidates: Vec<u32> = (sinks as u32..(len - recent) as u32).collect();
            candidates.sort_by(|&a, &b| {
                let (sa, sb) = (head_scores[a as usize], head_scores[b as usize]);
                // NaN ranks as most redundant.
                let key = |s: f32| if s.is_nan() { f32::INFINITY } else { s };
                key(sa).total_cmp(&key(sb)).then(a.cmp(&b))
            });
            candidates.truncate(middle);
            candidates.sort_unstable();
            rows.extend(0..sinks as u32);
            rows.extend(candidates);
            rows.extend((len - recent) as u32..len as u32);
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_policies_are_valid_from_the_minimum_budget() {
        for budget in [MIN_KV_BUDGET, 17, 64, 1000, 4096] {
            let policy = KvEviction::new(budget);
            policy.validate().unwrap();
            assert!(policy.target() >= policy.sinks + policy.recent);
        }
        assert!(KvEviction::new(8).validate().is_err());
        let wide = KvEviction {
            recent: 60,
            ..KvEviction::new(64)
        };
        assert!(wide.validate().is_err());
        assert_eq!("KeyDiff".parse::<KvScorer>(), Ok(KvScorer::KeyDiff));
        assert!("h2o".parse::<KvScorer>().is_err());
    }

    #[test]
    fn select_keeps_sinks_recent_and_the_most_distinct_keys() {
        let policy = KvEviction {
            budget: 32,
            sinks: 2,
            recent: 3,
            step: 4,
            scorer: KvScorer::KeyDiff,
        };
        let len = 12;
        // Head 0: similarity rises with the position, so the earliest
        // middle positions are the most distinct. Head 1: all equal but
        // position 6 (most distinct) and 7 (NaN).
        let mut scores: Vec<f32> = (0..len).map(|i| i as f32 / 10.0).collect();
        let mut head1 = vec![0.5; len];
        head1[6] = -1.0;
        head1[7] = f32::NAN;
        scores.extend(head1);
        let rows = policy.select(&scores, 2, len, 8);
        assert_eq!(rows[..8], [0, 1, 2, 3, 4, 9, 10, 11]);
        // Ties keep the earlier positions; NaN is dropped first.
        assert_eq!(rows[8..], [0, 1, 2, 3, 6, 9, 10, 11]);
        // Keeping everything is the identity; deterministic.
        assert_eq!(policy.select(&scores, 2, len, 20).len(), 2 * len);
        assert_eq!(policy.select(&scores, 2, len, 8), rows);
        // A budget below sinks + recent keeps the sinks first.
        assert_eq!(policy.select(&scores[..len], 1, len, 4), [0, 1, 10, 11]);
    }
}
