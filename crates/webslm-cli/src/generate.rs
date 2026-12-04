//! `webslm run` and `webslm chat`.

use std::io::{BufRead, Write};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use webslm_core::{ChatMessage, ContentPart, JsonGrammar, Media, SamplingParams};
use webslm_models::{
    ContextShift, GenerateOptions, Generation, LanguageModel, LoopDetection, MediaOptions, Session,
    ThinkingBudget,
};
use webslm_ops::Backend;

use crate::args::{AdapterArgs, ChatArgs, GenerationArgs, PrefixCacheMode, RunArgs};
use crate::model::{
    AdapterSpec, CheckpointSampling, LoadRequest, Loaded, describe_quantized, load, locate_adapter,
    locate_file, repo_of,
};
use crate::{CliResult, with_engine};

/// Loads the model named on the command line (with its adapter) on the
/// requested device and reports it on stderr.
/// A loaded model and the fingerprint parts of its prefix cache.
struct LoadedFor {
    loaded: Loaded,
    fingerprint: Vec<String>,
}

fn load_for(repo: &str, args: &GenerationArgs, adapter: &AdapterArgs) -> CliResult<LoadedFor> {
    let located = locate_file(repo, args.file.as_deref())?;
    let adapter = adapter
        .adapter
        .as_deref()
        .map(|a| locate_adapter(a, adapter.adapter_scale, adapter.adapter_mode))
        .transpose()?;
    let started = Instant::now();
    let request = LoadRequest {
        dir: located.dir.clone(),
        format: args.quant,
        activations: args.activations,
        context_length: args.ctx,
        kv_cache: args.kv.kv_cache(),
        kv_eviction: args.kv.kv_eviction(),
        adapter: adapter.clone(),
        device: args.device,
        quantized_dir: located.quantized_root(),
        deterministic: false,
        vision: true,
        mtp: args.speculative.loads_mtp(),
    };
    let loaded = load(&request)?;
    let fingerprint = webslm_native::prefix::fingerprint_parts(&request, &loaded);
    let elapsed = started.elapsed().as_secs_f64();
    if let Some(line) = loaded.quantized.as_ref().and_then(describe_quantized) {
        eprintln!("{line}");
    }
    if let Some(note) = &loaded.note {
        eprintln!("{note}");
    }
    with_engine!(&loaded.engine, lm => {
        eprintln!(
            "loaded {} ({:?}, {} layers, {}) in {elapsed:.2} s on {}",
            located.id,
            lm.model.architecture(),
            lm.model.layers().len(),
            lm.model.weight_format(),
            loaded.device,
        );
        eprintln!("memory: {}", lm.model.memory_report().describe());
        if let Some(spec) = &adapter {
            report_adapter(spec, lm);
        }
    });
    Ok(LoadedFor {
        loaded,
        fingerprint,
    })
}

/// The session of `run` and `chat`, with the prefix cache asked for
/// (off by default; `--prefix-cache` reads and writes the directory).
fn new_session<B: Backend>(
    lm: &Rc<LanguageModel<B>>,
    args: &GenerationArgs,
    fingerprint: &[String],
) -> CliResult<Session<B>> {
    let mut session = Session::new(Rc::clone(lm))?;
    if let Some(spec) = args.prefix.store(PrefixCacheMode::Off, false)? {
        let store = webslm_native::prefix::open_store(&spec);
        session.set_prefix_cache(Some(webslm_native::prefix::prefix_cache(
            lm,
            fingerprint,
            store,
        )));
    }
    Ok(session)
}

/// Prints what an adapter applies to, on stderr.
pub fn report_adapter<B: Backend>(spec: &AdapterSpec, lm: &LanguageModel<B>) {
    if let Some(report) = lm.adapter() {
        eprintln!(
            "applied adapter {} ({}, rank {}, scale {}) to {} modules",
            spec.id,
            report.mode,
            report.rank,
            report.scale,
            report.modules.len()
        );
    }
}

/// The sampling settings that differ from greedy decoding's, e.g.
/// `temperature 0.2, top-p 0.9`, or `greedy`.
pub fn describe_sampling(p: &SamplingParams) -> String {
    let mut parts = Vec::new();
    if p.is_greedy() {
        parts.push("greedy".to_owned());
    } else {
        parts.push(format!("temperature {}", p.temperature));
        if p.top_k != 0 {
            parts.push(format!("top-k {}", p.top_k));
        }
        if p.top_p != 1.0 {
            parts.push(format!("top-p {}", p.top_p));
        }
        if p.min_p != 0.0 {
            parts.push(format!("min-p {}", p.min_p));
        }
    }
    for (name, value, neutral) in [
        ("repetition penalty", p.repetition_penalty, 1.0),
        ("presence penalty", p.presence_penalty, 0.0),
        ("frequency penalty", p.frequency_penalty, 0.0),
    ] {
        if value != neutral {
            parts.push(format!("{name} {value}"));
        }
    }
    parts.join(", ")
}

/// Generation options from the flags, on top of the checkpoint's defaults
/// (the sampling its model card recommends, else its
/// `generation_config.json`'s: see [`CheckpointSampling`]). `repo` is the
/// Hub repository of the checkpoint, if any.
pub fn generate_options<B: Backend>(
    lm: &LanguageModel<B>,
    repo: Option<&str>,
    args: &GenerationArgs,
) -> CliResult<GenerateOptions> {
    let template_kwargs = args.template_kwargs();
    let mut sampling = CheckpointSampling::new(repo, &lm.config.model_type, &lm.generation_config)
        .resolve(args.temperature, &template_kwargs);
    if let Some(t) = args.temperature {
        sampling.temperature = t;
    }
    if let Some(k) = args.top_k {
        sampling.top_k = k;
    }
    if let Some(p) = args.top_p {
        sampling.top_p = p;
    }
    if let Some(p) = args.min_p {
        sampling.min_p = p;
    }
    if let Some(r) = args.repetition_penalty {
        sampling.repetition_penalty = r;
    }
    if let Some(p) = args.presence_penalty {
        sampling.presence_penalty = p;
    }
    if let Some(p) = args.frequency_penalty {
        sampling.frequency_penalty = p;
    }
    sampling.seed = args.seed;
    eprintln!("sampling: {}", describe_sampling(&sampling));
    let json = if let Some(path) = &args.json_schema {
        let schema: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Some(Arc::new(JsonGrammar::from_schema(&schema)?))
    } else if args.json {
        Some(Arc::new(JsonGrammar::any_object()))
    } else {
        None
    };
    Ok(GenerateOptions {
        max_new_tokens: args.max_tokens,
        sampling,
        stop: args
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect(),
        template_kwargs,
        json,
        thinking_budget: args.thinking_budget.map(ThinkingBudget::new),
        loop_detection: args.loop_detection.then(LoopDetection::default),
        context_shift: args.context_shift.then(ContextShift::default),
        speculative: args.speculative,
        ..GenerateOptions::default()
    })
}

/// Timing of one answer.
struct Timing {
    start: Instant,
    first_token: Option<Instant>,
}

/// Streams a generation to stdout and returns the text and timing.
fn stream<B: Backend>(generation: &mut Generation<'_, B>) -> CliResult<(String, Timing)> {
    let mut timing = Timing {
        start: Instant::now(),
        first_token: None,
    };
    let mut text = String::new();
    let mut stdout = std::io::stdout().lock();
    while let Some(step) = pollster::block_on(generation.next())? {
        timing.first_token.get_or_insert_with(Instant::now);
        if !step.text.is_empty() {
            write!(stdout, "{}", step.text)?;
            stdout.flush()?;
            text.push_str(&step.text);
        }
    }
    writeln!(stdout)?;
    Ok((text, timing))
}

/// Prints prompt, prefill and decode speeds on stderr.
fn report<B: Backend>(generation: &Generation<'_, B>, timing: &Timing) {
    let end = Instant::now();
    let stats = generation.stats();
    let mut line = format!(
        "prompt {} tokens ({} cached",
        stats.prompt_tokens, stats.reused_tokens
    );
    if stats.restored_tokens > 0 {
        line.push_str(&format!(
            ", {} from the prefix cache",
            stats.restored_tokens
        ));
    }
    line.push(')');
    if let Some(first) = timing.first_token {
        let ttft = (first - timing.start).as_secs_f64();
        let prefilled = stats.prompt_tokens - stats.reused_tokens;
        line.push_str(&format!(
            ", first token {:.0} ms ({:.1} prefill tokens/s)",
            ttft * 1e3,
            prefilled as f64 / ttft
        ));
        let decoded = stats.generated_tokens.saturating_sub(1);
        let decode_time = (end - first).as_secs_f64();
        if decoded > 0 && decode_time > 0.0 {
            line.push_str(&format!(
                ", {} tokens generated, {:.2} decode tokens/s",
                stats.generated_tokens,
                decoded as f64 / decode_time
            ));
        }
    }
    if stats.drafted_tokens > 0 {
        line.push_str(&format!(
            ", speculative: {} of {} drafted tokens accepted ({:.0}%) in {} passes",
            stats.accepted_tokens,
            stats.drafted_tokens,
            100.0 * stats.accepted_tokens as f64 / stats.drafted_tokens as f64,
            stats.speculative_passes
        ));
    }
    if let Some(finish) = generation.finish_reason() {
        line.push_str(&format!(", finish: {finish:?}"));
    }
    eprintln!("{line}");
}

/// `webslm run`.
pub fn run(args: RunArgs) -> CliResult {
    let LoadedFor {
        loaded,
        fingerprint,
    } = load_for(&args.repo, &args.generation, &args.adapter)?;
    with_engine!(loaded.engine, lm => run_with(Rc::new(lm), &args, &fingerprint))
}

/// The images and video of `--image` and `--video`, in that order.
fn flag_media(args: &GenerationArgs) -> CliResult<Vec<Media>> {
    let mut media = Vec::new();
    for path in &args.image {
        media.push(Media::Image(crate::media::load_image(path)?));
    }
    if let Some(path) = &args.video {
        let video = crate::media::load_video(path, args.video_fps, args.max_frames)?;
        eprintln!(
            "sampled {} frames of {}x{} from {}",
            video.frames.len(),
            video.frames[0].width(),
            video.frames[0].height(),
            path.display()
        );
        media.push(Media::Video(video));
    }
    Ok(media)
}

/// A user message: its images and videos, then the text.
fn user_message(text: &str, media: &[Media]) -> ChatMessage {
    if media.is_empty() {
        return ChatMessage::user(text);
    }
    let mut parts: Vec<ContentPart> = media
        .iter()
        .map(|m| match m {
            Media::Image(_) => ContentPart::Image,
            Media::Video(_) => ContentPart::Video,
        })
        .collect();
    parts.push(ContentPart::Text(text.to_owned()));
    ChatMessage::with_parts("user", parts)
}

/// How images and videos are preprocessed: the frames are already sampled
/// at `--video-fps`, at most `--max-frames`.
fn media_options(args: &GenerationArgs) -> MediaOptions {
    MediaOptions {
        max_frames: Some(args.max_frames),
        ..MediaOptions::default()
    }
}

/// Fails early when `media` is given to a model that cannot read it.
fn check_media<B: Backend>(lm: &LanguageModel<B>, media: &[Media]) -> CliResult {
    if media.is_empty() {
        return Ok(());
    }
    let Some(vision) = &lm.vision else {
        return Err(format!(
            "--image and --video need a vision-language model; {} reads text only",
            lm.config.model_type
        )
        .into());
    };
    if media.iter().any(|m| matches!(m, Media::Video(_))) && !vision.supports_video() {
        return Err(format!("{} takes images, not videos", lm.config.model_type).into());
    }
    Ok(())
}

fn run_with<B: Backend>(
    lm: Rc<LanguageModel<B>>,
    args: &RunArgs,
    fingerprint: &[String],
) -> CliResult {
    let options = generate_options(&lm, repo_of(&args.repo), &args.generation)?;
    let media = flag_media(&args.generation)?;
    check_media(&lm, &media)?;
    let mut session = new_session(&lm, &args.generation, fingerprint)?;
    let mut generation = if args.raw {
        if !media.is_empty() {
            return Err("--raw takes text only (no --image or --video)".into());
        }
        session.complete(&args.prompt, true, options)?
    } else {
        let mut messages = Vec::new();
        if let Some(system) = &args.generation.system {
            messages.push(ChatMessage::system(system));
        }
        messages.push(user_message(&args.prompt, &media));
        session.chat_with_media(&messages, &media, &media_options(&args.generation), options)?
    };
    let (_, timing) = stream(&mut generation)?;
    report(&generation, &timing);
    Ok(())
}

/// What the user typed at the chat prompt.
#[derive(Debug, PartialEq, Eq)]
enum Input {
    Message(String),
    /// `/image PATH`: attach an image to the next message.
    Image(String),
    /// `/video PATH`: attach a video to the next message.
    Video(String),
    Reset,
    Exit,
    Help,
    Empty,
}

fn parse_input(line: &str) -> Input {
    match line.trim() {
        "" => Input::Empty,
        "/exit" | "/quit" | "/bye" => Input::Exit,
        "/reset" | "/clear" => Input::Reset,
        "/help" | "/?" => Input::Help,
        text => {
            if let Some(path) = text.strip_prefix("/image ") {
                Input::Image(path.trim().to_owned())
            } else if let Some(path) = text.strip_prefix("/video ") {
                Input::Video(path.trim().to_owned())
            } else {
                Input::Message(text.to_owned())
            }
        }
    }
}

const CHAT_HELP: &str = "/image FILE and /video FILE attach to the next message, /reset clears the conversation, /exit quits";

/// `webslm chat`: a REPL keeping the conversation; earlier turns stay in
/// the KV cache, so each turn only prefills the new message.
pub fn chat(args: ChatArgs) -> CliResult {
    let LoadedFor {
        loaded,
        fingerprint,
    } = load_for(&args.repo, &args.generation, &args.adapter)?;
    with_engine!(loaded.engine, lm => chat_with(Rc::new(lm), &args, &fingerprint))
}

fn chat_with<B: Backend>(
    lm: Rc<LanguageModel<B>>,
    args: &ChatArgs,
    fingerprint: &[String],
) -> CliResult {
    let options = generate_options(&lm, repo_of(&args.repo), &args.generation)?;
    let mut session = new_session(&lm, &args.generation, fingerprint)?;
    let mut history = Vec::new();
    let system = args.generation.system.as_ref().map(ChatMessage::system);
    history.extend(system.clone());
    // The images and videos of the conversation, in order, and those
    // waiting for the next message (`--image` and `--video` go with the
    // first one).
    let mut media: Vec<Media> = Vec::new();
    let mut pending = flag_media(&args.generation)?;
    check_media(&lm, &pending)?;
    let media_options = media_options(&args.generation);
    if lm.vision.is_some() {
        eprintln!("type a message; {CHAT_HELP}");
    } else {
        eprintln!("type a message; /reset clears the conversation, /exit quits");
    }

    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        eprint!("> ");
        std::io::stderr().flush()?;
        let Some(line) = lines.next() else {
            eprintln!();
            return Ok(());
        };
        match parse_input(&line?) {
            Input::Empty => {}
            Input::Exit => return Ok(()),
            Input::Help => eprintln!("{CHAT_HELP}"),
            Input::Reset => {
                history.clear();
                history.extend(system.clone());
                media.clear();
                pending.clear();
                session.reset();
                eprintln!("(conversation cleared)");
            }
            Input::Image(path) => {
                let attached = crate::media::load_image(Path::new(&path))
                    .map(Media::Image)
                    .map_err(Into::into)
                    .and_then(|m| check_media(&lm, std::slice::from_ref(&m)).map(|()| m));
                match attached {
                    Ok(image) => {
                        pending.push(image);
                        eprintln!("(image attached to the next message)");
                    }
                    Err(e) => eprintln!("error: {e}"),
                }
            }
            Input::Video(path) => {
                let attached = crate::media::load_video(
                    Path::new(&path),
                    args.generation.video_fps,
                    args.generation.max_frames,
                )
                .map(Media::Video)
                .map_err(Into::into)
                .and_then(|m| check_media(&lm, std::slice::from_ref(&m)).map(|()| m));
                match attached {
                    Ok(video) => {
                        pending.push(video);
                        eprintln!("(video attached to the next message)");
                    }
                    Err(e) => eprintln!("error: {e}"),
                }
            }
            Input::Message(text) => {
                history.push(user_message(&text, &pending));
                media.append(&mut pending);
                let mut generation =
                    session.chat_with_media(&history, &media, &media_options, options.clone())?;
                let (answer, timing) = stream(&mut generation)?;
                report(&generation, &timing);
                drop(generation);
                history.push(ChatMessage::assistant(answer));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chat_commands() {
        assert_eq!(parse_input("  "), Input::Empty);
        assert_eq!(parse_input("/exit"), Input::Exit);
        assert_eq!(parse_input("/quit\n"), Input::Exit);
        assert_eq!(parse_input("/reset"), Input::Reset);
        assert_eq!(parse_input("/help"), Input::Help);
        assert_eq!(parse_input(" hello "), Input::Message("hello".to_owned()));
        assert_eq!(
            parse_input("/image a b.png"),
            Input::Image("a b.png".to_owned())
        );
        assert_eq!(
            parse_input("/video clip.mp4"),
            Input::Video("clip.mp4".to_owned())
        );
    }
}
