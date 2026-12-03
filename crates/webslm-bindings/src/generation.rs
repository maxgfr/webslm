//! The generation loop of `chat` and `generate`, shared by the bindings:
//! the prompt in pieces (so that a caller can follow it and stop it), then
//! one token at a time, each handed to a [`GenerationSink`] that may stop
//! the generation.

use std::future::Future;

use serde::Serialize;
use webslm_models::{FinishReason, Generation, Session, Step};
use webslm_ops::Backend;

use crate::error::{BindingError, INVALID_STATE};

/// Prompt tokens run between two calls of [`GenerationSink::prefill`].
pub const PREFILL_CHUNK: usize = 128;

/// Where a generation reports its progress.
pub trait GenerationSink {
    type Error: From<BindingError>;

    /// Whether the prompt runs in pieces of [`PREFILL_CHUNK`] tokens with
    /// [`GenerationSink::prefill`] called after each; otherwise it runs at
    /// once with the first token.
    fn wants_prefill(&self) -> bool;

    /// After a piece of the prompt: `done` of `total` positions. Returning
    /// `false` stops the generation before its first token.
    fn prefill(
        &mut self,
        done: usize,
        total: usize,
    ) -> impl Future<Output = Result<bool, Self::Error>>;

    /// After every token. Returning `false` stops the generation after this
    /// token (`finishReason: "aborted"`).
    fn token(&mut self, step: &Step) -> impl Future<Output = Result<bool, Self::Error>>;
}

/// What `chat` and `generate` resolve to (`timeToFirstTokenMs` and
/// `tokensPerSecond` are measured on the JavaScript side).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerationSummary {
    pub text: String,
    pub tokens: Vec<u32>,
    /// `"stop"`, `"stop_string"`, `"length"`, `"context_full"`, `"loop"` or
    /// `"aborted"`.
    pub finish_reason: &'static str,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    /// Prompt tokens loaded from the prefix cache (part of
    /// `reused_tokens`).
    pub restored_tokens: usize,
    pub generated_tokens: usize,
    pub dropped_tokens: usize,
    /// Speculative passes run (`speculative` option).
    pub speculative_passes: usize,
    /// Tokens drafted and verified by speculative passes.
    pub drafted_tokens: usize,
    /// Drafted tokens the model confirmed (`acceptedTokens /
    /// draftedTokens` is the acceptance rate).
    pub accepted_tokens: usize,
    /// Kernel dispatches recorded for the tokens after the first, on a GPU
    /// (`decodeDispatches / (generatedTokens - 1)` per decoded token);
    /// absent on the CPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_dispatches: Option<u64>,
    /// Positions in the session's cache afterwards.
    pub length: usize,
}

/// The `finishReason` of a generation that ended for `reason` (`None`:
/// it ran out of tokens).
pub fn finish_reason(reason: Option<FinishReason>) -> &'static str {
    match reason {
        Some(FinishReason::StopToken | FinishReason::Complete) => "stop",
        Some(FinishReason::StopString) => "stop_string",
        Some(FinishReason::ContextFull) => "context_full",
        Some(FinishReason::Loop) => "loop",
        Some(FinishReason::Aborted) => "aborted",
        Some(FinishReason::MaxTokens) | None => "length",
    }
}

/// Runs `generation` to its end, reporting to `sink`. `length` (the
/// session's length afterwards) is left at 0: the caller fills it in once
/// the generation released the session.
pub async fn drive<B: Backend, S: GenerationSink>(
    mut generation: Generation<'_, B>,
    sink: &mut S,
) -> Result<GenerationSummary, S::Error> {
    let mut text = String::new();
    let mut tokens = Vec::new();
    let mut stopped = false;
    if sink.wants_prefill() {
        loop {
            let (before, _) = generation.prefill(0).await.map_err(BindingError::from)?;
            let (done, total) = generation
                .prefill(PREFILL_CHUNK)
                .await
                .map_err(BindingError::from)?;
            if !sink.prefill(done, total).await? {
                stopped = true;
                break;
            }
            if done == before || done + 1 >= total {
                break;
            }
        }
    }
    while !stopped && let Some(step) = generation.next().await.map_err(BindingError::from)? {
        tokens.push(step.token);
        text.push_str(&step.text);
        if !sink.token(&step).await? && step.finish.is_none() {
            stopped = true;
            text.push_str(&generation.abort());
            break;
        }
    }
    let stats = generation.stats();
    let finish = if stopped {
        "aborted"
    } else {
        finish_reason(generation.finish_reason())
    };
    Ok(GenerationSummary {
        text,
        tokens,
        finish_reason: finish,
        prompt_tokens: stats.prompt_tokens,
        reused_tokens: stats.reused_tokens,
        restored_tokens: stats.restored_tokens,
        generated_tokens: stats.generated_tokens,
        dropped_tokens: stats.dropped_tokens,
        speculative_passes: stats.speculative_passes,
        drafted_tokens: stats.drafted_tokens,
        accepted_tokens: stats.accepted_tokens,
        decode_dispatches: stats.decode_dispatches,
        length: 0,
    })
}

/// Checks that `positions` more positions fit in `session` (`score` and
/// `step`).
pub fn check_room<B: Backend>(session: &Session<B>, positions: usize) -> Result<(), BindingError> {
    if positions == 0 {
        return Err(BindingError::invalid_argument("ids must not be empty"));
    }
    let capacity = session.state().capacity();
    if session.len() + positions > capacity {
        return Err(BindingError::new(
            INVALID_STATE,
            format!(
                "{positions} positions do not fit: the session holds {} of {capacity}",
                session.len()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finish_reasons_have_stable_names() {
        assert_eq!(finish_reason(Some(FinishReason::StopToken)), "stop");
        assert_eq!(finish_reason(Some(FinishReason::Complete)), "stop");
        assert_eq!(finish_reason(Some(FinishReason::StopString)), "stop_string");
        assert_eq!(
            finish_reason(Some(FinishReason::ContextFull)),
            "context_full"
        );
        assert_eq!(finish_reason(Some(FinishReason::Loop)), "loop");
        assert_eq!(finish_reason(Some(FinishReason::Aborted)), "aborted");
        assert_eq!(finish_reason(Some(FinishReason::MaxTokens)), "length");
        assert_eq!(finish_reason(None), "length");
    }

    #[test]
    fn summaries_serialize_in_camel_case() {
        let summary = GenerationSummary {
            text: "hi".to_owned(),
            tokens: vec![1, 2],
            finish_reason: "stop",
            prompt_tokens: 3,
            reused_tokens: 0,
            restored_tokens: 0,
            generated_tokens: 2,
            dropped_tokens: 0,
            speculative_passes: 1,
            drafted_tokens: 4,
            accepted_tokens: 3,
            decode_dispatches: None,
            length: 5,
        };
        let json = serde_json::to_value(&summary).unwrap();
        assert_eq!(json["finishReason"], "stop");
        assert_eq!(json["acceptedTokens"], 3);
        assert_eq!(json["promptTokens"], 3);
        assert_eq!(json["length"], 5);
        assert!(json.get("decodeDispatches").is_none());
        let on_gpu = GenerationSummary {
            decode_dispatches: Some(165),
            ..summary
        };
        assert_eq!(
            serde_json::to_value(&on_gpu).unwrap()["decodeDispatches"],
            165
        );
    }
}
