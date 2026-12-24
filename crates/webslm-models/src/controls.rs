//! Generation controls beyond sampling: logits processors, the thinking
//! budget, loop detection and context shifting.
//!
//! Their settings live in [`GenerateOptions`](crate::GenerateOptions); the
//! state they keep during a generation lives here.

use crate::error::Result;

/// Edits the logits of each sampled token: custom biases, external
/// memories, constraints. Attach one with
/// [`Generation::add_logits_processor`](crate::Generation::add_logits_processor).
///
/// Processors run in the order they were added, after the model and before
/// the sampler (penalties, temperature, top-k...); a JSON constraint
/// ([`GenerateOptions::json`](crate::GenerateOptions::json)) applies after
/// them. Forced tokens skip them.
pub trait LogitsProcessor {
    /// Edits `logits` (one entry per vocabulary id) in place. `generated`
    /// holds the tokens of this generation so far. Setting a logit to
    /// negative infinity forbids its token.
    fn process(&mut self, logits: &mut [f32], generated: &[u32]) -> Result<()>;

    /// Called with every token appended to the output, sampled or forced.
    fn accept(&mut self, token: u32) -> Result<()> {
        let _ = token;
        Ok(())
    }
}

/// Caps the reasoning of models that think in a tagged block before
/// answering (Qwen3's `<think>…</think>`).
///
/// Once the block has run for `max_tokens` tokens, the generation forces
/// `close` (one token at a time, without sampling) and the model goes on
/// with its answer. The block counts as open when the prompt ends inside it
/// (the chat template opened it) or when the model writes `open`; it is
/// closed by `close` (without surrounding whitespace) in the output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingBudget {
    /// Most tokens generated inside the block.
    pub max_tokens: usize,
    /// The tag opening the block.
    pub open: String,
    /// The text forced to close it.
    pub close: String,
}

impl ThinkingBudget {
    /// A budget of `max_tokens` for `<think>…</think>` blocks.
    pub fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            open: "<think>".to_owned(),
            close: "\n</think>\n\n".to_owned(),
        }
    }
}

/// Stops a generation that repeats itself (opt-in).
///
/// A loop is the last generated tokens being one sequence of `1..=max_ngram`
/// tokens repeated at least `repeats` times in a row, over at least
/// `min_tokens` tokens. With the defaults (32, 3, 32): one token repeated 32
/// times, a 4-token phrase 8 times, a 20-token sentence 3 times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopDetection {
    /// Longest repeated sequence looked for.
    pub max_ngram: usize,
    /// Fewest consecutive repetitions.
    pub repeats: usize,
    /// Fewest tokens the repetitions must cover.
    pub min_tokens: usize,
}

impl Default for LoopDetection {
    fn default() -> Self {
        Self {
            max_ngram: 32,
            repeats: 3,
            min_tokens: 32,
        }
    }
}

impl LoopDetection {
    /// Whether `tokens` ends with a loop.
    pub fn detect(&self, tokens: &[u32]) -> bool {
        let n = tokens.len();
        (1..=self.max_ngram.max(1)).any(|period| {
            let repeats = self.repeats.max(2).max(self.min_tokens.div_ceil(period));
            let span = period * repeats;
            span <= n && (n - span + period..n).all(|i| tokens[i] == tokens[i - period])
        })
    }
}

/// What a generation does when its session's context is full (opt-in; the
/// default is to stop with
/// [`FinishReason::ContextFull`](crate::FinishReason::ContextFull)).
///
/// The oldest tokens after the first `keep` are dropped (half of them each
/// time) and the rest is recomputed, so a long chat keeps going while the
/// start of the context (the system prompt) stays. A prompt longer than the
/// context is cut the same way before it runs. Dropped tokens are gone: the
/// model no longer sees them. See also
/// [`Session::shift_context`](crate::Session::shift_context).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ContextShift {
    /// Leading tokens always kept. `None` keeps the system message when
    /// chatting ([`Session::chat`](crate::Session::chat)) and nothing for raw
    /// completions.
    pub keep: Option<usize>,
}

/// Where a generation stands with respect to a reasoning block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Thinking {
    /// Not in a block yet; look for the open tag from this text offset.
    Outside { from: usize },
    /// In a block opened at this text offset, `count` tokens in.
    Inside { from: usize, count: usize },
    /// The closing text was forced; waiting for it to show up.
    Closing { from: usize },
    /// The block is closed.
    Closed,
}

/// Tracks reasoning blocks in the decoded output.
#[derive(Debug, Clone)]
pub(crate) struct ThinkingTracker {
    pub state: Thinking,
    open: String,
    /// The closing tag, trimmed (`</think>`).
    close_tag: String,
    /// What is forced when the budget runs out.
    pub close_text: String,
    budget: Option<usize>,
}

impl ThinkingTracker {
    /// `prompt_tail` is the end of the decoded prompt: a block it opens and
    /// does not close is open from the start.
    pub fn new(open: &str, close: &str, budget: Option<usize>, prompt_tail: &str) -> Self {
        let close_tag = close.trim().to_owned();
        let opened = match (prompt_tail.rfind(open), prompt_tail.rfind(&close_tag)) {
            (Some(o), Some(c)) => o > c,
            (Some(_), None) => true,
            _ => false,
        };
        Self {
            state: if opened {
                Thinking::Inside { from: 0, count: 0 }
            } else {
                Thinking::Outside { from: 0 }
            },
            open: open.to_owned(),
            close_tag,
            close_text: close.to_owned(),
            budget,
        }
    }

    /// Whether the output is inside a reasoning block.
    pub fn inside(&self) -> bool {
        matches!(
            self.state,
            Thinking::Inside { .. } | Thinking::Closing { .. }
        )
    }

    /// No block opens any more: an opening tag met from here on is text.
    pub fn expect_no_block(&mut self) {
        if matches!(self.state, Thinking::Outside { .. }) {
            self.state = Thinking::Closed;
        }
    }

    /// Updates the state after one more token, `text` being all the decoded
    /// output so far. Returns `true` when the budget is spent and the
    /// closing text must be forced.
    pub fn update(&mut self, text: &str) -> bool {
        match self.state {
            Thinking::Outside { from } => {
                if let Some(at) = text[from..].find(&self.open) {
                    self.state = Thinking::Inside {
                        from: from + at + self.open.len(),
                        count: 0,
                    };
                }
                false
            }
            Thinking::Inside { from, count } => {
                if text[from..].contains(&self.close_tag) {
                    self.state = Thinking::Closed;
                    false
                } else if self.budget.is_some_and(|b| count + 1 >= b) {
                    self.state = Thinking::Closing { from };
                    true
                } else {
                    self.state = Thinking::Inside {
                        from,
                        count: count + 1,
                    };
                    false
                }
            }
            Thinking::Closing { from } => {
                if text[from..].contains(&self.close_tag) {
                    self.state = Thinking::Closed;
                }
                false
            }
            Thinking::Closed => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loops_are_detected() {
        let detection = LoopDetection {
            max_ngram: 4,
            repeats: 3,
            min_tokens: 6,
        };
        assert!(!detection.detect(&[]));
        assert!(!detection.detect(&[1, 2, 3, 4, 5, 6, 7]));
        // One token six times (6 >= min_tokens).
        assert!(detection.detect(&[9, 5, 5, 5, 5, 5, 5]));
        assert!(!detection.detect(&[9, 5, 5, 5, 5, 5]));
        // A pair three times.
        assert!(detection.detect(&[0, 1, 2, 1, 2, 1, 2]));
        assert!(!detection.detect(&[0, 1, 2, 1, 2, 1, 3]));
        // Longer than max_ngram: not looked for.
        let five: Vec<u32> = (0..3).flat_map(|_| [1, 2, 3, 4, 5]).collect();
        assert!(!detection.detect(&five));
        assert!(LoopDetection::default().detect(&[7; 32]));
        assert!(!LoopDetection::default().detect(&[7; 31]));
    }

    #[test]
    fn thinking_blocks_are_tracked() {
        let mut t = ThinkingTracker::new("<think>", "\n</think>\n\n", Some(3), "user\nassistant\n");
        assert!(!t.inside());
        assert!(!t.update("<thi"));
        assert!(!t.update("<think>"));
        assert!(t.inside());
        assert!(!t.update("<think>a"));
        assert!(!t.update("<think>a b"));
        // Third token inside the block: the budget is spent.
        assert!(t.update("<think>a b c"));
        assert!(t.inside());
        assert!(!t.update("<think>a b c\n</think>"));
        assert!(!t.inside());
        assert_eq!(t.state, Thinking::Closed);

        // Opened by the prompt, closed by the model.
        let mut t = ThinkingTracker::new("<think>", "</think>", None, "assistant\n<think>\n");
        assert!(t.inside());
        assert!(!t.update("x</think>"));
        assert!(!t.inside());
        // A closed block in the prompt (thinking disabled).
        let t = ThinkingTracker::new("<think>", "</think>", None, "<think>\n\n</think>\n\n");
        assert!(!t.inside());
    }
}
