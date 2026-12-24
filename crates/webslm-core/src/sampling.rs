//! Picking the next token from logits.
//!
//! Processing follows `transformers`' order: repetition penalty (and the
//! OpenAI-style presence and frequency penalties), then temperature, top-k,
//! top-p and min-p, then a draw from the remaining distribution. A
//! temperature of zero means greedy decoding (argmax after the penalties).
//!
//! The random generator is a seeded xoshiro256**, so runs are reproducible
//! and no OS entropy source is needed when a seed is given: the same seed,
//! settings and logits always draw the same tokens.
//!
//! [`logsumexp`] and [`top_logprobs`] turn logits into log-probabilities
//! (per-token log-probs of a generation).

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
    /// OpenAI presence penalty: subtracted once from the logit of every
    /// token already generated (`0` disables; negative values encourage
    /// repetition).
    pub presence_penalty: f32,
    /// OpenAI frequency penalty: subtracted from the logit of every token
    /// already generated, times the number of times it was generated (`0`
    /// disables).
    pub frequency_penalty: f32,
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
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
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

/// Applies the OpenAI presence and frequency penalties in place:
/// `logit[t] -= presence * (count[t] > 0) + frequency * count[t]`, where
/// `count[t]` is the number of times `t` occurs in `generated`.
pub fn apply_presence_frequency_penalty(
    logits: &mut [f32],
    generated: &[u32],
    presence: f32,
    frequency: f32,
) {
    if presence == 0.0 && frequency == 0.0 {
        return;
    }
    let mut counts = std::collections::HashMap::<u32, u32>::with_capacity(generated.len());
    for &id in generated {
        *counts.entry(id).or_default() += 1;
    }
    for (id, count) in counts {
        if let Some(logit) = logits.get_mut(id as usize) {
            *logit -= presence + frequency * count as f32;
        }
    }
}

/// `log(sum(exp(logits)))`, computed stably in f64. Infinite or NaN logits
/// are skipped; an all-masked row gives negative infinity.
pub fn logsumexp(logits: &[f32]) -> f32 {
    let max = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    let sum: f64 = logits
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| libm::exp(f64::from(v - max)))
        .sum();
    (f64::from(max) + libm::log(sum)) as f32
}

/// A token and its log-probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenLogprob {
    /// The token id.
    pub token: u32,
    /// Natural log of its probability.
    pub logprob: f32,
}

/// The `n` most likely tokens of `logits`, most likely first (ties keep the
/// lower id first), with their log-probabilities.
pub fn top_logprobs(logits: &[f32], n: usize) -> Vec<TokenLogprob> {
    if n == 0 || logits.is_empty() {
        return Vec::new();
    }
    let lse = logsumexp(logits);
    let mut ids: Vec<u32> = (0..logits.len() as u32)
        .filter(|&i| !logits[i as usize].is_nan())
        .collect();
    let order = |a: &u32, b: &u32| {
        logits[*b as usize]
            .partial_cmp(&logits[*a as usize])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(b))
    };
    if n < ids.len() {
        ids.select_nth_unstable_by(n - 1, order);
        ids.truncate(n);
    }
    ids.sort_by(order);
    ids.into_iter()
        .map(|token| TokenLogprob {
            token,
            logprob: logits[token as usize] - lse,
        })
        .collect()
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
    /// tokens seen so far (prompt and generated), used by every penalty.
    pub fn sample(&mut self, logits: &mut [f32], context: &[u32]) -> u32 {
        self.sample_with_history(logits, context, context)
    }

    /// Picks a token like [`Sampler::sample`], with the repetition penalty
    /// applied over `context` (prompt and generated tokens, as in
    /// `transformers`) and the presence and frequency penalties over
    /// `generated` only (as in the OpenAI API and vLLM).
    pub fn sample_with_history(
        &mut self,
        logits: &mut [f32],
        context: &[u32],
        generated: &[u32],
    ) -> u32 {
        let p = &self.params;
        apply_repetition_penalty(logits, context, p.repetition_penalty);
        apply_presence_frequency_penalty(
            logits,
            generated,
            p.presence_penalty,
            p.frequency_penalty,
        );
        if p.is_greedy() || logits.len() <= 1 {
            return argmax(logits);
        }

        // Candidates sorted by decreasing logit, truncated to top-k.
        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .map(|(i, &v)| (i as u32, v))
            .collect();
        if candidates.is_empty() {
            return 0;
        }
        // No distribution to draw from: every token is masked out
        // (constrained decoding gone wrong), or dividing by a tiny
        // temperature overflowed, whose limit is greedy decoding.
        let max = candidates
            .iter()
            .fold(f32::NEG_INFINITY, |max, c| max.max(c.1));
        if !(max / p.temperature).is_finite() {
            return argmax(logits);
        }
        // Ties go to the smaller id, so the order (and thus every draw) is
        // the same as from a backend's `top_k`.
        let by_logit = |a: &(u32, f32), b: &(u32, f32)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then(a.0.cmp(&b.0))
        };
        if p.top_k > 0 && p.top_k < candidates.len() {
            candidates.select_nth_unstable_by(p.top_k - 1, by_logit);
            candidates.truncate(p.top_k);
        }
        candidates.sort_by(by_logit);
        // Divided once in order: the division may round two logits to the
        // same value.
        for (_, v) in &mut candidates {
            *v /= p.temperature;
        }
        self.draw(&candidates)
    }

    /// How many of the largest logits [`Sampler::sample_candidates`] needs
    /// to pick exactly what [`Sampler::sample`] would, or `None` when every
    /// logit matters (a repetition, presence or frequency penalty, or
    /// temperature sampling without top-k). Lets a backend select the candidates on its side
    /// (`webslm_ops::Backend::top_k`) instead of returning all logits.
    pub fn candidates_needed(&self) -> Option<usize> {
        let p = &self.params;
        if p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 {
            None
        } else if p.is_greedy() {
            Some(1)
        } else {
            (p.top_k > 0).then_some(p.top_k)
        }
    }

    /// Picks a token from the top logits of a step, given as `(id, logit)`
    /// sorted by decreasing logit (ties by increasing id), at least
    /// [`Sampler::candidates_needed`] of them when available.
    pub fn sample_candidates(&mut self, top: &[(u32, f32)]) -> u32 {
        let p = &self.params;
        if top.is_empty() {
            return 0;
        }
        if p.is_greedy() {
            return top[0].0;
        }
        let keep = if p.top_k > 0 {
            p.top_k.min(top.len())
        } else {
            top.len()
        };
        let candidates: Vec<(u32, f32)> = top[..keep]
            .iter()
            .map(|&(id, v)| (id, v / p.temperature))
            .collect();
        // As in `sample_with_history`.
        if !candidates[0].1.is_finite() {
            return candidates[0].0;
        }
        self.draw(&candidates)
    }

    /// Softmax, top-p and min-p over candidates sorted by decreasing
    /// logit (already divided by the temperature), then one draw.
    fn draw(&mut self, candidates: &[(u32, f32)]) -> u32 {
        let p = &self.params;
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
    fn candidates_give_the_same_draws_as_full_logits() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 37) % 11) as f32 * 0.3).collect();
        let sorted = |k: usize| {
            let mut c: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            c.truncate(k);
            c
        };
        for params in [
            SamplingParams::greedy(),
            SamplingParams {
                temperature: 0.8,
                top_k: 7,
                top_p: 0.9,
                min_p: 0.05,
                seed: Some(5),
                ..SamplingParams::greedy()
            },
        ] {
            let mut full = Sampler::new(params.clone());
            let mut top = Sampler::new(params.clone());
            let k = top.candidates_needed().unwrap();
            for _ in 0..100 {
                assert_eq!(
                    full.sample(&mut logits.clone(), &[]),
                    top.sample_candidates(&sorted(k))
                );
            }
        }
        // Penalties and unrestricted temperature sampling need every logit.
        let penalized = SamplingParams {
            repetition_penalty: 1.1,
            ..SamplingParams::greedy()
        };
        assert_eq!(Sampler::new(penalized).candidates_needed(), None);
        let presence = SamplingParams {
            presence_penalty: 0.5,
            ..SamplingParams::greedy()
        };
        assert_eq!(Sampler::new(presence).candidates_needed(), None);
        let unrestricted = SamplingParams {
            temperature: 1.0,
            ..SamplingParams::greedy()
        };
        assert_eq!(Sampler::new(unrestricted).candidates_needed(), None);
    }

    #[test]
    fn logits_equal_once_divided_by_the_temperature_keep_their_order() {
        let logits = [1.500_000_4_f32, 1.500_000_5, 0.0];
        assert!(logits[0] < logits[1]);
        let params = SamplingParams {
            temperature: 0.7,
            top_k: 2,
            top_p: 0.4,
            seed: Some(1),
            ..SamplingParams::greedy()
        };
        assert_eq!(
            logits[0] / params.temperature,
            logits[1] / params.temperature
        );
        let top = [(1, logits[1]), (0, logits[0])];
        assert_eq!(Sampler::new(params.clone()).sample_candidates(&top), 1);
        assert_eq!(Sampler::new(params).sample(&mut logits.clone(), &[]), 1);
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
    fn presence_and_frequency_penalties_follow_openai() {
        let mut logits = [1.0f32, 1.0, 1.0];
        apply_presence_frequency_penalty(&mut logits, &[0, 0, 1], 0.5, 0.25);
        assert_eq!(logits, [1.0 - 0.5 - 0.5, 1.0 - 0.5 - 0.25, 1.0]);
        // Only generated tokens count, not the prompt.
        let mut sampler = Sampler::new(SamplingParams {
            presence_penalty: 2.0,
            ..SamplingParams::greedy()
        });
        assert_eq!(sampler.sample_with_history(&mut [2.0, 1.0], &[0], &[]), 0);
        assert_eq!(sampler.sample_with_history(&mut [2.0, 1.0], &[0], &[0]), 1);
    }

    #[test]
    fn log_probabilities() {
        let logits = [0.0f32, 1.0, f32::NEG_INFINITY, 1.0];
        let lse = logsumexp(&logits);
        let expected = (1.0f64 + 2.0 * std::f64::consts::E).ln() as f32;
        assert!((lse - expected).abs() < 1e-6);
        let top = top_logprobs(&logits, 2);
        assert_eq!(top.iter().map(|t| t.token).collect::<Vec<_>>(), [1, 3]);
        assert!((top[0].logprob - (1.0 - expected)).abs() < 1e-6);
        let all = top_logprobs(&logits, 10);
        assert_eq!(all.len(), 4);
        let total: f32 = all.iter().map(|t| t.logprob.exp()).sum();
        assert!((total - 1.0).abs() < 1e-6);
        assert_eq!(logsumexp(&[f32::NEG_INFINITY]), f32::NEG_INFINITY);
    }

    #[test]
    fn masked_tokens_are_never_sampled() {
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 1.5,
            seed: Some(3),
            ..SamplingParams::greedy()
        });
        for _ in 0..100 {
            let mut logits = [5.0f32, f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY];
            let token = sampler.sample(&mut logits, &[]);
            assert!(token == 0 || token == 2);
        }
        let mut all_masked = [f32::NEG_INFINITY; 3];
        assert_eq!(sampler.sample(&mut all_masked, &[]), 0);
    }

    #[test]
    fn rng_is_uniform_enough() {
        let mut rng = Rng::new(3);
        let mean: f64 = (0..10_000).map(|_| rng.next_f64()).sum::<f64>() / 10_000.0;
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
    }

    #[test]
    fn overflowing_temperatures_pick_the_most_likely_token() {
        // Dividing by a tiny temperature overflows to an infinity, in both
        // directions, as do infinite logits: the limit is greedy decoding.
        let tiny = f32::from_bits(1);
        for logits in [
            [1.0, 5.0, 3.0, 5.0],
            [-9.0, -2.0, -7.0, -2.0],
            [0.0, f32::INFINITY, 3.0, f32::INFINITY],
        ] {
            for (temperature, top_k) in [(tiny, 0), (tiny, 3), (1e-40, 2)] {
                let mut sampler = Sampler::new(SamplingParams {
                    temperature,
                    top_k,
                    seed: Some(7),
                    ..SamplingParams::greedy()
                });
                let what = format!("{logits:?} at {temperature:e}, top-k {top_k}");
                assert_eq!(sampler.sample(&mut logits.clone(), &[]), 1, "{what}");
                let mut top: Vec<(u32, f32)> = (0..).zip(logits).collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                assert_eq!(sampler.sample_candidates(&top), 1, "{what} (candidates)");
            }
        }
    }
}
