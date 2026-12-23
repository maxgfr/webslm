//! `webslm transcribe`: speech to text with a speech recognition model
//! (Whisper), streamed to stdout or printed as JSON.

use std::io::Write;
use std::time::Instant;

use webslm_models::{TranscribeOptions, supported_speech_types};
use webslm_native::{LoadRequest, load_speech, with_speech};

use crate::CliResult;
use crate::args::TranscribeArgs;
use crate::model::locate;

/// Loads the model, reads the audio and prints its transcription: the
/// text as it is recognized, or `{ model, text, language, duration,
/// segments: [{ id, start, end, text }] }` with `--json`. Timings go to
/// stderr.
pub fn run(args: TranscribeArgs) -> CliResult {
    let audio = crate::media::load_audio(&args.file)?;
    let located = locate(&args.repo)?;
    if !webslm_native::is_speech(&located.dir) {
        return Err(format!(
            "{} is not a speech recognition model webslm runs (model_type {})",
            located.id,
            supported_speech_types().join(", ")
        )
        .into());
    }
    let request = LoadRequest {
        dir: located.dir.clone(),
        format: args.quant,
        activations: webslm_models::Activations::Quantized,
        context_length: None,
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: None,
        adapter: None,
        device: args.device,
        quantized_dir: None,
        deterministic: false,
        vision: false,
        mtp: false,
    };
    let loaded = load_speech(&request)?;
    eprintln!(
        "loaded {} on {} ({})",
        located.id,
        loaded.device,
        loaded.format.as_str()
    );
    if let Some(note) = &loaded.note {
        eprintln!("{note}");
    }
    let options = TranscribeOptions {
        language: args.language.clone(),
        task: args.task,
        max_new_tokens: None,
    };
    let start = Instant::now();
    let stream = !args.json;
    let mut stdout = std::io::stdout();
    let mut first = true;
    let result = with_speech!(&loaded.engine, model => {
        pollster::block_on(model.transcribe(&audio, &options, |text| {
            if stream && !text.is_empty() {
                // The first piece starts with Whisper's leading space.
                let text = if first { text.trim_start() } else { text };
                first = false;
                let _ = write!(stdout, "{text}");
                let _ = stdout.flush();
            }
            true
        }))?
    });
    let elapsed = start.elapsed().as_secs_f64();
    if stream {
        println!();
    } else {
        let segments: Vec<_> = result
            .segments
            .iter()
            .enumerate()
            .map(|(id, s)| {
                serde_json::json!({"id": id, "start": s.start, "end": s.end, "text": s.text})
            })
            .collect();
        let out = serde_json::json!({
            "model": located.id,
            "text": result.text,
            "language": result.language,
            "duration": result.duration,
            "segments": segments,
        });
        println!("{}", serde_json::to_string(&out)?);
    }
    let rtf = if result.duration > 0.0 {
        elapsed / result.duration
    } else {
        0.0
    };
    eprintln!(
        "{:.1} s of audio in {elapsed:.2} s (real-time factor {rtf:.3}), {} tokens{}",
        result.duration,
        result.num_tokens(),
        result
            .language
            .as_deref()
            .map(|l| format!(", language {l}"))
            .unwrap_or_default()
    );
    Ok(())
}
