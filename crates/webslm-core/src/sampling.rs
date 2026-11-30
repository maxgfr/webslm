//! Picking the next token from logits.
//!
//! Processing follows `transformers`' order: repetition penalty, then
//! temperature, top-k, top-p and min-p, then a draw from the remaining
//! distribution. A temperature of zero means greedy decoding (argmax after the
//! repetition penalty).
//!
//! The random generator is a seeded xoshiro256**, so runs are reproducible
//! and no OS entropy source is needed when a seed is given.

use std::cmp::Ordering;
use std::hash::{BuildHasher, Hasher};

/// Sampling settings. [`Default`] is greedy decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature; `0` selects greedy decoding.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens (`0` disables).
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probability sums to `top_p`
    /// (`1` disables).
    pub top_p: f32,
    /// Drop tokens less likely than `min_p` times the most likely one (`0`
    /// disables).
    pub min_p: f32,
    /// Penalty applied to the logits of tokens already in the context, as in
    /// CTRL: positive logits are divided by it, negative ones multiplied
    /// (`1` disables).
    pub repetition_penalty: f32,
    /// Seed of the random generator. `None` draws one from the process's
    /// hash-map randomness, which needs no extra entropy dependency.
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplingParams {
    /// Deterministic argmax decoding.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }

    /// Whether these settings decode greedily.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }
}

/// xoshiro256** seeded with splitmix64.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// A generator fully determined by `seed`.
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A seed from the standard library's per-process hash-map keys.
fn entropy_seed() -> u64 {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(0x5eed);
    hasher.finish()
}

/// Index of the largest logit (the first one on ties, like `torch.argmax`).
/// NaN never wins.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    let mut best_value = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_value {
            best = i;
            best_value = v;
        }
    }
    best as u32
}

/// Applies the CTRL repetition penalty in place to every token of `context`
/// (each token once).
pub fn apply_repetition_penalty(logits: &mut [f32], context: &[u32], penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    let mut seen = std::collections::HashSet::with_capacity(context.len());
    for &id in context {
        if seen.insert(id)
            && let Some(logit) = logits.get_mut(id as usize)
        {
            *logit = if *logit > 0.0 {
                *logit / penalty
            } else {
                *logit * penalty
            };
        }
    }
}

/// Stateful sampler: settings plus random generator.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplingParams,
    rng: Rng,
}

impl Sampler {
    /// A sampler seeded from `params.seed` (or from process randomness).
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(entropy_seed);
        Self {
            params,
            rng: Rng::new(seed),
        }
    }

    /// The settings.
    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// Picks a token. `logits` is modified in place; `context` holds the
    /// tokens seen so far (prompt and generated), used by the repetition
    /// penalty.
    pub fn sample(&mut self, logits: &mut [f32], context: &[u32]) -> u32 {
        let p = &self.params;
        apply_repetition_penalty(logits, context, p.repetition_penalty);
        if p.is_greedy() || logits.len() <= 1 {
            return argmax(logits);
        }

        // Candidates sorted by decreasing logit, truncated to top-k.
        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .map(|(i, &v)| (i as u32, v / p.temperature))
            .collect();
        if candidates.is_empty() {
            return 0;
        }
        let by_logit =
            |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal);
        if p.top_k > 0 && p.top_k < candidates.len() {
            candidates.select_nth_unstable_by(p.top_k - 1, by_logit);
            candidates.truncate(p.top_k);
        }
        candidates.sort_by(by_logit);

        // Softmax over the candidates.
        let max = candidates[0].1;
        let mut probs: Vec<f64> = candidates
            .iter()
            .map(|&(_, v)| libm::exp(f64::from(v - max)))
            .collect();
        let total: f64 = probs.iter().sum();
        probs.iter_mut().for_each(|q| *q /= total);

        // Top-p: smallest prefix reaching the mass, at least one token.
        let mut keep = probs.len();
        if p.top_p < 1.0 {
            let mut cumulative = 0.0;
            for (i, q) in probs.iter().enumerate() {
                cumulative += q;
                if cumulative >= f64::from(p.top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
        // Min-p: relative to the most likely token.
        if p.min_p > 0.0 {
            let threshold = probs[0] * f64::from(p.min_p);
            keep = keep.min(probs.iter().take_while(|&&q| q >= threshold).count().max(1));
        }
        let probs = &probs[..keep];

        let total: f64 = probs.iter().sum();
        let mut draw = self.rng.next_f64() * total;
        for (i, q) in probs.iter().enumerate() {
            draw -= q;
            if draw < 0.0 {
                return candidates[i].0;
            }
        }
        candidates[keep - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_first_maximum() {
        let mut sampler = Sampler::new(SamplingParams::greedy());
        assert_eq!(sampler.sample(&mut [0.1, 3.0, 3.0, -1.0], &[]), 1);
        assert_eq!(argmax(&[f32::NAN, 1.0]), 1);
    }

    #[test]
    fn repetition_penalty_follows_ctrl() {
        let mut logits = [2.0, -2.0, 1.0];
        apply_repetition_penalty(&mut logits, &[0, 1, 1], 2.0);
        assert_eq!(logits, [1.0, -4.0, 1.0]);
        // Greedy decoding sees the penalty too.
        let mut sampler = Sampler::new(SamplingParams {
            repetition_penalty: 4.0,
            ..SamplingParams::greedy()
        });
        assert_eq!(sampler.sample(&mut [2.0, 1.0], &[0]), 1);
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let params = SamplingParams {
            temperature: 1.0,
            seed: Some(42),
            ..SamplingParams::greedy()
        };
        let logits = [0.5f32, 0.4, 0.3, 0.2, 0.1];
        let run = || {
            let mut sampler = Sampler::new(params.clone());
            (0..32)
                .map(|_| sampler.sample(&mut logits.clone(), &[]))
                .collect::<Vec<_>>()
        };
        let first = run();
        assert_eq!(first, run());
        // With five near-equal logits, several tokens show up.
        let distinct: std::collections::HashSet<_> = first.iter().collect();
        assert!(distinct.len() > 2);
    }

    #[test]
    fn top_k_and_top_p_restrict_candidates() {
        let logits = [5.0f32, 4.9, 0.0, -1.0];
        let mut top_k = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_k: 2,
            seed: Some(1),
            ..SamplingParams::greedy()
        });
        let mut top_p = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            seed: Some(1),
            ..SamplingParams::greedy()
        });
        for _ in 0..200 {
            assert!(top_k.sample(&mut logits.clone(), &[]) < 2);
            // The first token alone holds about 51% of the mass.
            assert_eq!(top_p.sample(&mut logits.clone(), &[]), 0);
        }
    }

    #[test]
    fn min_p_drops_unlikely_tokens() {
        let logits = [3.0f32, 2.9, -5.0, -6.0];
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 1.0,
            min_p: 0.1,
            seed: Some(7),
            ..SamplingParams::greedy()
        });
        for _ in 0..200 {
            assert!(sampler.sample(&mut logits.clone(), &[]) < 2);
        }
    }

    #[test]
    fn rng_is_uniform_enough() {
        let mut rng = Rng::new(3);
        let mean: f64 = (0..10_000).map(|_| rng.next_f64()).sum::<f64>() / 10_000.0;
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
    }
}
