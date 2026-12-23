//! `transcribe`: the audio a binding receives, its options and the result
//! both bindings return.
//!
//! The audio is either PCM samples (`Float32Array`, mono, at
//! `sampleRate`, 16 kHz by default) or the bytes of a WAV file. Other
//! containers (MP3, Ogg, WebM...) are decoded by the host before: the
//! browser with `AudioContext`, Node with `ffmpeg` (see the npm package).

use serde::{Deserialize, Serialize};
use webslm_core::Audio;
use webslm_core::audio::{SPEECH_SAMPLE_RATE, is_wav};
use webslm_models::{SpeechModel, Task, TranscribeOptions, Transcription};
use webslm_ops::Backend;

use crate::error::BindingError;
use crate::options::parse_json;

/// Options of `transcribe`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TranscribeOptionsJs {
    /// The spoken language: a code (`"en"`), an English name or a token
    /// (default: detected).
    pub language: Option<String>,
    /// `"transcribe"` (default) or `"translate"` (into English).
    pub task: Option<String>,
    /// Largest number of tokens per 30 s window.
    pub max_new_tokens: Option<usize>,
    /// Sample rate of PCM input (default 16000); ignored for a WAV file.
    pub sample_rate: Option<u32>,
}

impl TranscribeOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "transcribe options")
    }

    pub fn to_transcribe_options(&self) -> Result<TranscribeOptions, BindingError> {
        let task = match &self.task {
            Some(task) => task
                .parse::<Task>()
                .map_err(BindingError::invalid_argument)?,
            None => Task::Transcribe,
        };
        if self.max_new_tokens == Some(0) {
            return Err(BindingError::invalid_argument(
                "maxNewTokens must be positive",
            ));
        }
        Ok(TranscribeOptions {
            language: self.language.clone().filter(|l| !l.trim().is_empty()),
            task,
            max_new_tokens: self.max_new_tokens,
        })
    }

    /// Mono audio from PCM samples at `sampleRate` (16 kHz by default).
    pub fn pcm(&self, samples: Vec<f32>) -> Result<Audio, BindingError> {
        let rate = self.sample_rate.unwrap_or(SPEECH_SAMPLE_RATE);
        Ok(Audio::new(samples, rate)?)
    }
}

/// Mono audio from the bytes of a WAV file.
pub fn decode_audio_file(bytes: &[u8]) -> Result<Audio, BindingError> {
    if !is_wav(bytes) {
        return Err(BindingError::invalid_argument(
            "the audio is not a WAV file: pass PCM samples or a WAV file \
             (the npm package decodes other formats with AudioContext in browsers and ffmpeg in Node)",
        ));
    }
    Ok(Audio::decode_wav(bytes)?)
}

/// One 30 s window of a transcription.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SegmentJs {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
}

/// What `transcribe` resolves to.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptionJs {
    pub text: String,
    /// The language code used (given or detected); `null` for English-only
    /// models.
    pub language: Option<String>,
    /// Length of the audio, in seconds.
    pub duration: f64,
    pub segments: Vec<SegmentJs>,
    /// Tokens generated.
    pub tokens: usize,
    /// Whether the callback (or a cancellation) stopped it early.
    pub stopped: bool,
}

impl From<Transcription> for TranscriptionJs {
    fn from(t: Transcription) -> Self {
        let tokens = t.num_tokens();
        Self {
            text: t.text,
            language: t.language,
            duration: t.duration,
            segments: t
                .segments
                .into_iter()
                .enumerate()
                .map(|(id, s)| SegmentJs {
                    id,
                    start: s.start,
                    end: s.end,
                    text: s.text,
                    tokens: s.tokens,
                })
                .collect(),
            tokens,
            stopped: t.stopped,
        }
    }
}

/// Transcribes `audio` with the options of `options_json`; `on_text` sees
/// the text as it is generated (awaited, so that a host can yield to its
/// event loop) and stops by returning `false`; an empty text only asks
/// whether to go on (see [`SpeechModel::transcribe`]).
pub async fn transcribe<B: Backend>(
    model: &SpeechModel<B>,
    audio: &Audio,
    options: &TranscribeOptionsJs,
    on_text: impl AsyncFnMut(&str) -> bool,
) -> Result<TranscriptionJs, BindingError> {
    let options = options.to_transcribe_options()?;
    Ok(model
        .transcribe_with(audio, &options, on_text)
        .await?
        .into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_options_and_audio() {
        let o = TranscribeOptionsJs::parse(
            r#"{"language":"fr","task":"translate","maxNewTokens":10,"sampleRate":8000}"#,
        )
        .unwrap();
        let t = o.to_transcribe_options().unwrap();
        assert_eq!(t.language.as_deref(), Some("fr"));
        assert_eq!(t.task, Task::Translate);
        assert_eq!(t.max_new_tokens, Some(10));
        assert_eq!(o.pcm(vec![0.0; 4]).unwrap().sample_rate, 8000);
        assert!(
            TranscribeOptionsJs::parse(r#"{"task":"summarize"}"#)
                .unwrap()
                .to_transcribe_options()
                .is_err()
        );
        assert!(TranscribeOptionsJs::parse(r#"{"speed":2}"#).is_err());
        let defaults = TranscribeOptionsJs::parse("").unwrap();
        assert_eq!(defaults.pcm(vec![]).unwrap().sample_rate, 16000);
        assert_eq!(
            decode_audio_file(b"OggS....").unwrap_err().code,
            crate::error::INVALID_ARGUMENT
        );
    }
}
