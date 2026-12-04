//! Draft-free speculative decoding.
//!
//! A decode step runs the whole network for one token, and on a GPU (or a
//! CPU with idle cores) a pass over a few positions costs little more than
//! a pass over one: the weights are read once either way. Speculative
//! decoding guesses the next tokens, runs the pending token and the
//! guesses through the model in one pass, and keeps the guesses the model
//! agrees with, so one pass can yield several tokens.
//!
//! Here the guesses come from the text itself, with no draft model and no
//! extra weights ([`Drafter`]): an n-gram model over the session's tokens
//! (prompt, earlier turns and the answer so far) proposes the continuation
//! of the latest tokens wherever they occurred before. Contexts of 1 to 4
//! tokens are mixed, longer ones weighing more, which predicts well when
//! the answer copies or echoes its context (code edits, extraction,
//! summaries, structured output, repeated phrases) and proposes nothing
//! otherwise.
//!
//! # Verification
//!
//! The pending token and `k` drafted tokens run in one forward pass that
//! returns the logits of all `k + 1` positions; on a GPU they are reduced
//! to their few best candidates in the same command buffer, so a window
//! reads back `k + 1` short lists instead of one per token. Position `i`
//! is sampled exactly as plain decoding would sample it (same penalties
//! over the same history, same random draw), and the window stops at the
//! first position whose token differs from the draft: that token is still
//! correct, and is emitted. With greedy decoding the output is therefore
//! the plain greedy output. With sampling, this is the standard
//! speculative-sampling rule for a deterministic draft (accept the drafted
//! token with probability `p(d) / q(d) = p(d)`, else draw from the residual
//! `p` without `d`), realised by drawing from `p` and comparing: the
//! output distribution is unchanged, and with a seed the tokens are the
//! very tokens plain decoding draws, since each emitted token consumes the
//! random draw it would have consumed without speculation.
//!
//! # Rollback
//!
//! Positions of rejected drafts are dropped from the state. Attention
//! caches forget them ([`TextModel::truncate_state`](crate::TextModel::truncate_state)).
//! Layers that cannot rewind (convolution histories, Gated DeltaNet
//! states, sliding-window rings) are copied before the window. After a
//! rejection, convolution histories and Gated DeltaNet states are restored
//! and their updates run again over the accepted rows from the inputs the
//! verification pass kept (the convolution inputs and the gates: no
//! projection, attention or MLP runs again), which leaves them exactly as
//! the pass had them at that row. Sliding-window rings (LFM3) are restored
//! and the network runs again over the accepted tokens. Windows never
//! cross a point where an int8 or int4 KV cache quantizes a group or where
//! KV eviction makes room, so those happen at the same positions as in
//! plain decoding.
//!
//! # Width
//!
//! [`Speculative::Auto`] picks the number of drafted tokens per pass from
//! the measured cost of passes of each width on this device and the
//! acceptance seen so far in the generation, and drafts nothing (plain
//! decoding) when no width pays off: on a slow GPU or a busy CPU a wide
//! pass can cost more than the tokens it saves. Pass costs are measured
//! with a wall clock, natively `std::time::Instant`; in a browser the
//! bindings install one ([`set_clock`]). Without a clock the costs follow
//! a fixed model.
//!
//! # MTP drafting
//!
//! Qwen3.5 checkpoints ship a multi-token prediction head ([`crate::mtp`]),
//! loaded on request ([`LoadOptions::mtp`](crate::LoadOptions::mtp)): one
//! extra attention layer that reads the model's last hidden state and the
//! next token and predicts the token after it, so it drafts on free-form
//! text too, where the n-gram model has nothing to copy.
//! [`Speculative::Mtp`] drafts with it alone; [`Speculative::Auto`] uses the
//! n-gram drafts when they pay and the head otherwise, when it is loaded.
//! Drafting stops once the product of the drafts' probabilities, scaled by
//! how well those probabilities predicted acceptance so far, falls below
//! 0.4; the window is then the prefix with the best expected
//! tokens per unit of pass cost, a rejection counting the re-run that
//! sliding-window rings need. The head keeps its own attention cache,
//! rolled back with the model's state. Verification is unchanged, so the
//! output is the plain output.
//!
//! On Qwen3.5-0.8B the head's drafts are accepted far more often than the
//! n-gram drafts on free-form text, and since a rejection only runs the
//! Gated DeltaNet recurrences again over the accepted rows (see
//! [Rollback](self#rollback)), it speeds free-form answers up too (about
//! 1.2x on Metal, against 0.9x when a rejection ran the whole network
//! again); where the answer echoes its context (code edits, extraction,
//! summaries) `Auto` takes the n-gram drafts or the head's, whichever
//! pays. Loaders that know the mode load the head for `Auto` and the MTP
//! modes ([`Speculative::loads_mtp`]); `Auto` uses it when it is loaded.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

/// How a generation speculates ([`GenerateOptions::speculative`](crate::GenerateOptions::speculative)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Speculative {
    /// One token per forward pass.
    #[default]
    Off,
    /// Drafts as many tokens per pass as pay off on this device, from none
    /// (plain decoding) to [`AUTO_MAX_DRAFT`]. With the multi-token
    /// prediction head loaded, drafts with it where the n-gram drafts do
    /// not pay.
    Auto,
    /// Drafts up to this many tokens per pass (1 to [`MAX_DRAFT`])
    /// whenever the drafter proposes some, whatever they cost.
    Draft(usize),
    /// Drafts with the checkpoint's multi-token prediction head (see
    /// [MTP drafting](self#mtp-drafting)), as many tokens per pass as pay
    /// off on this device, from none to [`AUTO_MAX_DRAFT`]. Needs a model
    /// loaded with [`LoadOptions::mtp`](crate::LoadOptions::mtp) from a
    /// checkpoint that has the head.
    Mtp,
    /// Drafts this many tokens per pass (1 to [`MAX_DRAFT`]) with the
    /// multi-token prediction head, whatever they cost.
    MtpDraft(usize),
}

/// Most tokens [`Speculative::Draft`] drafts per pass.
pub const MAX_DRAFT: usize = 15;

/// Most tokens [`Speculative::Auto`] drafts per pass.
pub const AUTO_MAX_DRAFT: usize = 7;

impl Speculative {
    /// Whether speculation is off.
    pub fn is_off(self) -> bool {
        self.max_draft() == 0
    }

    /// Most tokens drafted per pass.
    pub fn max_draft(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Auto | Self::Mtp => AUTO_MAX_DRAFT,
            Self::Draft(k) | Self::MtpDraft(k) => k.min(MAX_DRAFT),
        }
    }

    /// Whether only the multi-token prediction head drafts (the MTP modes,
    /// which need it loaded).
    pub fn uses_mtp(self) -> bool {
        matches!(self, Self::Mtp | Self::MtpDraft(_))
    }

    /// Whether loaders that know the mode in advance (the CLI, the server)
    /// load the multi-token prediction head
    /// ([`LoadOptions::mtp`](crate::LoadOptions::mtp), ignored for
    /// checkpoints without one): for the MTP modes, and for
    /// [`Speculative::Auto`], which drafts with it where the n-gram drafts
    /// do not pay ([MTP drafting](self#mtp-drafting)).
    pub fn loads_mtp(self) -> bool {
        matches!(self, Self::Auto | Self::Mtp | Self::MtpDraft(_))
    }

    /// Whether the width of each pass is chosen from measured costs
    /// ([`Speculative::Auto`], [`Speculative::Mtp`]).
    pub fn is_adaptive(self) -> bool {
        matches!(self, Self::Auto | Self::Mtp)
    }
}

impl Speculative {
    /// Reads the JSON form the bindings and the server take: `"off"`,
    /// `"auto"`, `"mtp"` (or `"mtp:k"`), a number of drafted tokens per
    /// pass (`0` is off), or a boolean (`true` is auto); `null` is off.
    pub fn from_json(value: &serde_json::Value) -> Result<Self, String> {
        use serde_json::Value;
        let invalid = || {
            format!(
                "speculative must be \"off\", \"auto\", \"mtp\", \"mtp:k\", a draft length from 1 to {MAX_DRAFT} or a boolean, got {value}"
            )
        };
        match value {
            Value::Null | Value::Bool(false) => Ok(Self::Off),
            Value::Bool(true) => Ok(Self::Auto),
            Value::String(s) => s.parse().map_err(|_| invalid()),
            Value::Number(n) => match n.as_u64() {
                Some(0) => Ok(Self::Off),
                Some(k) if k <= MAX_DRAFT as u64 => Ok(Self::Draft(k as usize)),
                _ => Err(invalid()),
            },
            _ => Err(invalid()),
        }
    }
}

impl fmt::Display for Speculative {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Auto => f.write_str("auto"),
            Self::Draft(k) => write!(f, "{k}"),
            Self::Mtp => f.write_str("mtp"),
            Self::MtpDraft(k) => write!(f, "mtp:{k}"),
        }
    }
}

impl FromStr for Speculative {
    type Err = String;

    /// `off` (or `0`), `auto`, the number of tokens drafted per pass,
    /// `mtp`, or `mtp:k` (k tokens drafted per pass by the MTP head).
    fn from_str(s: &str) -> Result<Self, String> {
        let invalid = || {
            format!(
                "speculative `{s}` (expected off, auto, mtp, mtp:k or a draft length k from 1 to {MAX_DRAFT})"
            )
        };
        let length = |k: &str| match k.parse::<usize>() {
            Ok(k) if (1..=MAX_DRAFT).contains(&k) => Ok(k),
            _ => Err(invalid()),
        };
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "false" | "none" | "0" => Ok(Self::Off),
            "auto" | "true" => Ok(Self::Auto),
            "mtp" => Ok(Self::Mtp),
            other => match other.strip_prefix("mtp:") {
                Some(k) => length(k).map(Self::MtpDraft),
                None => length(other).map(Self::Draft),
            },
        }
    }
}

static CLOCK: OnceLock<fn() -> f64> = OnceLock::new();

/// Installs the wall clock (milliseconds, any origin) [`Speculative::Auto`]
/// measures passes with, for targets without `std::time::Instant`
/// (`wasm32-unknown-unknown`: the browser bindings pass
/// `performance.now`). Returns `false` if a clock was already installed.
pub fn set_clock(clock: fn() -> f64) -> bool {
    CLOCK.set(clock).is_ok()
}

/// Milliseconds since an arbitrary origin, when a clock is available.
pub(crate) fn now_ms() -> Option<f64> {
    if let Some(clock) = CLOCK.get() {
        return Some(clock());
    }
    native_now_ms()
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn native_now_ms() -> Option<f64> {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    Some(
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
            * 1e3,
    )
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn native_now_ms() -> Option<f64> {
    None
}

/// Longest context (in tokens) the drafter matches.
const ORDERS: usize = 4;

/// Shortest context a draft must match.
const MIN_ORDER: usize = 2;

/// Lowest mixed probability of a drafted token: drafting stops below it.
const MIN_CONFIDENCE: f64 = 0.5;

/// A token seen after a context, how often, and where last.
#[derive(Debug, Clone, Copy)]
struct Next {
    token: u32,
    count: u32,
    last: u32,
}

/// The draft-free proposer: an n-gram model over the tokens of the
/// session (see the [module docs](self)).
///
/// It indexes every context of 1 to 4 tokens with the tokens that followed
/// it. To draft, it looks up the latest tokens at each length, mixes the
/// continuations seen after each (longer contexts weigh four times more
/// than the next shorter one; ties go to the most recent), and extends the
/// draft with the winner while a context of at least two tokens matched
/// and the winner's mixed probability stays at or above one half.
#[derive(Debug, Clone, Default)]
pub struct Drafter {
    tokens: Vec<u32>,
    table: HashMap<u64, Vec<Next>>,
}

/// Hash of an n-gram (the length is part of the key).
fn key(context: &[u32]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ context.len() as u64;
    for &t in context {
        h = (h ^ u64::from(t)).wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    // splitmix64 finalizer.
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

impl Drafter {
    /// A drafter over `history`, oldest token first.
    pub fn new(history: &[u32]) -> Self {
        let mut drafter = Self {
            tokens: Vec::with_capacity(history.len() + 256),
            table: HashMap::with_capacity(history.len() * 2),
        };
        for &t in history {
            drafter.push(t);
        }
        drafter
    }

    /// Tokens seen so far.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no token was seen.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Appends the tokens of `tokens`.
    pub fn extend(&mut self, tokens: impl IntoIterator<Item = u32>) {
        for t in tokens {
            self.push(t);
        }
    }

    /// Appends a token of the sequence.
    pub fn push(&mut self, token: u32) {
        let len = self.tokens.len();
        let at = u32::try_from(len).unwrap_or(u32::MAX);
        for n in 1..=ORDERS.min(len) {
            let nexts = self.table.entry(key(&self.tokens[len - n..])).or_default();
            match nexts.iter_mut().find(|x| x.token == token) {
                Some(x) => {
                    x.count = x.count.saturating_add(1);
                    x.last = at;
                }
                None => nexts.push(Next {
                    token,
                    count: 1,
                    last: at,
                }),
            }
        }
        self.tokens.push(token);
    }

    /// The most likely token after `context` and its mixed probability,
    /// when a context of at least [`MIN_ORDER`] tokens matched.
    fn predict(&self, context: &[u32]) -> Option<(u32, f64)> {
        let mut scores: Vec<(u32, f64, u32)> = Vec::new();
        let (mut longest, mut total_weight) = (0, 0.0);
        for n in (1..=ORDERS.min(context.len())).rev() {
            let Some(nexts) = self.table.get(&key(&context[context.len() - n..])) else {
                continue;
            };
            longest = longest.max(n);
            let weight = f64::from(1u32 << (2 * n));
            let count: u32 = nexts.iter().map(|x| x.count).sum();
            total_weight += weight;
            for x in nexts {
                let score = weight * f64::from(x.count) / f64::from(count.max(1));
                match scores.iter_mut().find(|s| s.0 == x.token) {
                    Some(s) => {
                        s.1 += score;
                        s.2 = s.2.max(x.last);
                    }
                    None => scores.push((x.token, score, x.last)),
                }
            }
        }
        if longest < MIN_ORDER {
            return None;
        }
        scores
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))
            .map(|(token, score, _)| (token, score / total_weight))
    }

    /// Up to `max` tokens likely to follow the sequence.
    pub fn draft(&self, max: usize) -> Vec<u32> {
        let mut context: Vec<u32> =
            self.tokens[self.tokens.len().saturating_sub(ORDERS)..].to_vec();
        let mut out = Vec::new();
        while out.len() < max {
            match self.predict(&context) {
                Some((token, confidence)) if confidence >= MIN_CONFIDENCE => {
                    out.push(token);
                    context.push(token);
                    if context.len() > ORDERS {
                        context.remove(0);
                    }
                }
                _ => break,
            }
        }
        out
    }
}

/// An exponential moving average of a pass's duration.
#[derive(Debug, Clone, Copy, Default)]
struct Cost {
    ms: f64,
    samples: u32,
}

impl Cost {
    /// Adds a measurement; the first one is skipped (one-time costs).
    fn add(&mut self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        self.samples = self.samples.saturating_add(1);
        match self.samples {
            1 => {}
            2 => self.ms = ms,
            _ => self.ms += COST_EMA * (ms - self.ms),
        }
    }
}

/// Measured cost of forward passes by number of positions, on one model
/// and device; shared by the generations of a model.
#[derive(Debug, Clone, Default)]
pub(crate) struct CostProfile {
    /// Index `i`: passes over `i` positions (1 is a plain decode step).
    rows: [Cost; MAX_DRAFT + 2],
}

/// Weight of a new measurement.
const COST_EMA: f64 = 0.25;

/// Relative cost of each extra position when nothing was measured.
const PRIOR_SLOPE: f64 = 0.1;

impl CostProfile {
    /// Records a pass over `rows` positions that took `ms`. The first pass
    /// of each width is skipped: it includes one-time costs (GPU pipeline
    /// compilation, buffer growth).
    pub(crate) fn record(&mut self, rows: usize, ms: f64) {
        if let Some(cost) = self.rows.get_mut(rows) {
            cost.add(ms);
        }
    }

    /// Whether plain steps were measured.
    pub(crate) fn measured(&self) -> bool {
        self.estimate(1).is_some()
    }

    /// How many of the tokens the MTP head drafted to verify (0: a plain
    /// step): the count that maximises the expected tokens per
    /// millisecond. `probs` are the head's probabilities of its drafts;
    /// `calibration` scales the chance that the first `j` are all
    /// accepted (their product) to what was seen; `recurrent` models pay
    /// a run of the accepted tokens after a rejection. The drafting itself
    /// is spent already and does not count.
    pub(crate) fn mtp_window(&self, probs: &[f32], calibration: f64, recurrent: bool) -> usize {
        let Some(plain) = self.estimate(1) else {
            return 0;
        };
        let rerun = if recurrent { plain } else { 0.0 };
        let (mut best, mut rate) = (0, 1.0 / plain);
        let (mut all, mut expected) = (1.0, 1.0);
        for (i, &p) in probs.iter().enumerate() {
            let j = i + 1;
            all *= f64::from(p);
            let accepted = (calibration * all).min(1.0);
            expected += accepted;
            let verify = self
                .estimate(j + 1)
                .unwrap_or(plain * (1.0 + PRIOR_SLOPE * j as f64));
            let r = expected / (verify + (1.0 - accepted) * rerun);
            if r > rate {
                (best, rate) = (j, r);
            }
        }
        best
    }

    /// The cost of a pass over `rows` positions: measured, else
    /// extrapolated from a plain step (slightly optimistic, so that widths
    /// get tried and measured), else `None`.
    fn estimate(&self, rows: usize) -> Option<f64> {
        let cost = self.rows.get(rows)?;
        if cost.samples >= 2 {
            return Some(cost.ms);
        }
        let plain = self.rows[1];
        (plain.samples >= 2).then(|| plain.ms * (1.0 + PRIOR_SLOPE * (rows - 1) as f64))
    }
}

/// [`Speculative::Mtp`] drafts another token while the calibrated chance
/// that every drafted token is accepted stays at or above this.
pub(crate) const MTP_FLOOR: f64 = 0.4;

/// Plain steps with a draft available between two probes, when
/// [`Speculative::Auto`] decided speculation does not pay off.
const PROBE_EVERY: usize = 16;

/// Decay of the acceptance counts per window.
const ACCEPT_DECAY: f64 = 0.9;

/// Chooses the width of each window and tracks the acceptance of drafted
/// tokens in one generation.
#[derive(Debug, Clone)]
pub(crate) struct Controller {
    mode: Speculative,
    /// Decayed counts of drafted tokens accepted, and of drafted tokens
    /// checked (accepted ones plus the first rejected one of a window).
    accepted: f64,
    checked: f64,
    /// Plain steps taken while a draft was available, since the last
    /// window.
    skipped: usize,
    /// Decayed sums of the drafted tokens the MTP head expected to be
    /// accepted (the sum over a window of the products of its
    /// probabilities) and of those accepted, which calibrate its
    /// probabilities.
    mtp_expected: f64,
    mtp_accepted: f64,
}

impl Controller {
    pub(crate) fn new(mode: Speculative) -> Self {
        Self {
            mode,
            // A prior of one acceptance in two.
            accepted: 1.0,
            checked: 2.0,
            skipped: 0,
            mtp_expected: 1.0,
            mtp_accepted: 1.0,
        }
    }

    /// The factor from the MTP head's probabilities to the acceptance seen
    /// so far.
    pub(crate) fn mtp_calibration(&self) -> f64 {
        (self.mtp_accepted / self.mtp_expected).clamp(0.25, 2.0)
    }

    /// Records a window of drafts of the MTP head whose acceptance the
    /// head put at `expected` tokens, and that accepted `accepted`.
    pub(crate) fn record_mtp(&mut self, expected: f64, accepted: usize) {
        self.mtp_expected = self.mtp_expected * ACCEPT_DECAY + expected;
        self.mtp_accepted = self.mtp_accepted * ACCEPT_DECAY + accepted as f64;
    }

    pub(crate) fn mode(&self) -> Speculative {
        self.mode
    }

    /// Probability that a drafted token is accepted, given the earlier
    /// ones were.
    fn acceptance(&self) -> f64 {
        (self.accepted / self.checked).clamp(0.0, 0.99)
    }

    /// How many of `available` drafted tokens to verify in the next pass
    /// (0: a plain step).
    pub(crate) fn width(&mut self, available: usize, costs: &CostProfile) -> usize {
        let available = available.min(self.mode.max_draft());
        if available == 0 {
            return 0;
        }
        if !self.mode.is_adaptive() {
            return available;
        }
        let alpha = self.acceptance();
        // Expected tokens of a window of `j` drafts: 1 + alpha + ... + alpha^j.
        let expected = |j: usize| (1.0 - alpha.powi(j as i32 + 1)) / (1.0 - alpha);
        let (best, _) = match costs.estimate(1) {
            Some(plain) => (1..=available).fold((0, 1.0 / plain), |(best, rate), j| {
                let cost = costs
                    .estimate(j + 1)
                    .unwrap_or(plain * (1.0 + PRIOR_SLOPE * j as f64));
                let r = expected(j) / cost;
                if r > rate { (j, r) } else { (best, rate) }
            }),
            // Plain steps are measured first.
            None => (0, 0.0),
        };
        if best > 0 {
            self.skipped = 0;
            return best;
        }
        // Keep the acceptance estimate current with a short window now and
        // then, once plain steps are measured.
        self.skipped += 1;
        if costs.estimate(1).is_some() && self.skipped >= PROBE_EVERY {
            self.skipped = 0;
            return available.min(2);
        }
        0
    }

    /// Records a window that verified `drafted` tokens and accepted the
    /// first `accepted`.
    pub(crate) fn record(&mut self, drafted: usize, accepted: usize) {
        let checked = accepted + usize::from(accepted < drafted);
        self.accepted = self.accepted * ACCEPT_DECAY + accepted as f64;
        self.checked = self.checked * ACCEPT_DECAY + checked as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modes() {
        assert_eq!("off".parse(), Ok(Speculative::Off));
        assert_eq!("0".parse(), Ok(Speculative::Off));
        assert_eq!("Auto".parse(), Ok(Speculative::Auto));
        assert_eq!("4".parse(), Ok(Speculative::Draft(4)));
        assert!("16".parse::<Speculative>().is_err());
        assert!("fast".parse::<Speculative>().is_err());
        for mode in [Speculative::Off, Speculative::Auto, Speculative::Draft(3)] {
            assert_eq!(mode.to_string().parse(), Ok(mode));
        }
        assert!(Speculative::Off.is_off());
        let json = |v: serde_json::Value| Speculative::from_json(&v);
        assert_eq!(json(serde_json::json!(true)), Ok(Speculative::Auto));
        assert_eq!(json(serde_json::json!(null)), Ok(Speculative::Off));
        assert_eq!(json(serde_json::json!(0)), Ok(Speculative::Off));
        assert_eq!(json(serde_json::json!(3)), Ok(Speculative::Draft(3)));
        assert_eq!(json(serde_json::json!("auto")), Ok(Speculative::Auto));
        assert!(json(serde_json::json!(16)).is_err());
        assert!(json(serde_json::json!(-1)).is_err());
        assert!(json(serde_json::json!([2])).is_err());
        assert_eq!(Speculative::Draft(40).max_draft(), MAX_DRAFT);
    }

    #[test]
    fn drafts_the_continuation_of_a_repeated_context() {
        // "a b c d e f" then "a b c" again: the drafter continues "d e f".
        let mut drafter = Drafter::new(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 3]);
        assert_eq!(drafter.draft(3), [4, 5, 6]);
        // The draft stops where the history stops matching.
        assert_eq!(drafter.draft(10), [4, 5, 6, 9, 1, 2, 3, 4, 5, 6]);
        drafter.push(7);
        // "2 3 7" was never seen; "3 7" neither: no draft.
        assert!(drafter.draft(4).is_empty());
    }

    #[test]
    fn needs_a_context_of_two_tokens() {
        // Only the single token 5 matches.
        let drafter = Drafter::new(&[5, 6, 8, 5]);
        assert!(drafter.draft(2).is_empty());
    }

    #[test]
    fn prefers_the_most_recent_and_most_frequent_continuation() {
        // "1 2" was followed by 3, then by 4: equal counts, 4 is more recent.
        let drafter = Drafter::new(&[1, 2, 3, 0, 1, 2, 4, 0, 1, 2]);
        assert_eq!(drafter.draft(1), [4]);
        // Seen twice after "1 2", 3 wins over the more recent 4.
        let drafter = Drafter::new(&[1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 4, 0, 1, 2]);
        assert_eq!(drafter.draft(1), [3]);
    }

    #[test]
    fn stops_on_uncertain_continuations() {
        // "7 8" was followed by four different tokens: no majority.
        let drafter = Drafter::new(&[7, 8, 1, 7, 8, 2, 7, 8, 3, 7, 8, 4, 7, 8]);
        assert!(drafter.draft(3).is_empty());
    }

    #[test]
    fn fixed_width_drafts_what_is_available() {
        let mut c = Controller::new(Speculative::Draft(4));
        let costs = CostProfile::default();
        assert_eq!(c.width(10, &costs), 4);
        assert_eq!(c.width(2, &costs), 2);
        assert_eq!(c.width(0, &costs), 0);
        let mut off = Controller::new(Speculative::Off);
        assert_eq!(off.width(5, &costs), 0);
    }

    fn profile(plain: f64, slope: f64) -> CostProfile {
        let mut costs = CostProfile::default();
        for rows in 1..=AUTO_MAX_DRAFT + 1 {
            for _ in 0..3 {
                costs.record(rows, plain * (1.0 + slope * (rows - 1) as f64));
            }
        }
        costs
    }

    #[test]
    fn auto_measures_plain_steps_first() {
        let mut c = Controller::new(Speculative::Auto);
        assert_eq!(c.width(4, &CostProfile::default()), 0);
    }

    #[test]
    fn auto_speculates_when_cheap_and_accepted() {
        let costs = profile(10.0, 0.05);
        let mut c = Controller::new(Speculative::Auto);
        for _ in 0..20 {
            c.record(4, 4);
        }
        assert_eq!(c.width(7, &costs), 7);
    }

    #[test]
    fn auto_falls_back_to_plain_decoding() {
        // Every extra position costs as much as a plain step: nothing pays.
        let costs = profile(10.0, 1.0);
        let mut c = Controller::new(Speculative::Auto);
        for _ in 0..20 {
            c.record(4, 1);
        }
        let widths: Vec<usize> = (0..PROBE_EVERY).map(|_| c.width(4, &costs)).collect();
        // Plain steps, with one probe to keep the acceptance current.
        assert_eq!(widths.iter().filter(|&&w| w > 0).count(), 1);
        assert_eq!(widths[PROBE_EVERY - 1], 2);
        // Rarely accepted drafts do not pay even on a cheap device.
        let costs = profile(10.0, 0.2);
        let mut c = Controller::new(Speculative::Auto);
        for _ in 0..40 {
            c.record(3, 0);
        }
        assert_eq!(c.width(3, &costs), 0);
    }

    #[test]
    fn cost_profile_skips_the_first_pass() {
        let mut costs = CostProfile::default();
        costs.record(1, 100.0);
        assert_eq!(costs.estimate(1), None);
        costs.record(1, 10.0);
        assert_eq!(costs.estimate(1), Some(10.0));
        // Unmeasured widths extrapolate from the plain step.
        let estimate = costs.estimate(3).expect("extrapolated");
        assert!((estimate - 12.0).abs() < 1e-9);
    }
}
