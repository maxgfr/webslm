//! `webslm run` and `webslm chat`.

use std::io::{BufRead, Write};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use webslm_core::{ChatMessage, JsonGrammar, SamplingParams};
use webslm_models::{
    ContextShift, GenerateOptions, Generation, LanguageModel, LoopDetection, Session,
    ThinkingBudget,
};
use webslm_ops::Backend;

use crate::args::{AdapterArgs, ChatArgs, GenerationArgs, RunArgs};
use crate::model::{
    AdapterSpec, CheckpointSampling, LoadRequest, Loaded, describe_quantized, load, locate_adapter,
    locate_file, repo_of,
};
use crate::{CliResult, with_engine};

/// Loads the model named on the command line (with its adapter) on the
/// requested device and reports it on stderr.
fn load_for(repo: &str, args: &GenerationArgs, adapter: &AdapterArgs) -> CliResult<Loaded> {
    let located = locate_file(repo, args.file.as_deref())?;
    let adapter = adapter
        .adapter
        .as_deref()
        .map(|a| locate_adapter(a, adapter.adapter_scale, adapter.adapter_mode))
        .transpose()?;
    let started = Instant::now();
    let loaded = load(&LoadRequest {
        dir: located.dir.clone(),
        format: args.quant,
        activations: args.activations,
        context_length: args.ctx,
        adapter: adapter.clone(),
        device: args.device,
        quantized_dir: located.quantized_root(),
        deterministic: false,
    })?;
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
        if let Some(spec) = &adapter {
            report_adapter(spec, lm);
        }
    });
    Ok(loaded)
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
        "prompt {} tokens ({} cached)",
        stats.prompt_tokens, stats.reused_tokens
    );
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
    if let Some(finish) = generation.finish_reason() {
        line.push_str(&format!(", finish: {finish:?}"));
    }
    eprintln!("{line}");
}

/// `webslm run`.
pub fn run(args: RunArgs) -> CliResult {
    let loaded = load_for(&args.repo, &args.generation, &args.adapter)?;
    with_engine!(loaded.engine, lm => run_with(Rc::new(lm), &args))
}

fn run_with<B: Backend>(lm: Rc<LanguageModel<B>>, args: &RunArgs) -> CliResult {
    let options = generate_options(&lm, repo_of(&args.repo), &args.generation)?;
    let mut session = Session::new(Rc::clone(&lm))?;
    let mut generation = if args.raw {
        session.complete(&args.prompt, true, options)?
    } else {
        let mut messages = Vec::new();
        if let Some(system) = &args.generation.system {
            messages.push(ChatMessage::system(system));
        }
        messages.push(ChatMessage::user(&args.prompt));
        session.chat(&messages, options)?
    };
    let (_, timing) = stream(&mut generation)?;
    report(&generation, &timing);
    Ok(())
}

/// What the user typed at the chat prompt.
#[derive(Debug, PartialEq, Eq)]
enum Input {
    Message(String),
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
        text => Input::Message(text.to_owned()),
    }
}

/// `webslm chat`: a REPL keeping the conversation; earlier turns stay in
/// the KV cache, so each turn only prefills the new message.
pub fn chat(args: ChatArgs) -> CliResult {
    let loaded = load_for(&args.repo, &args.generation, &args.adapter)?;
    with_engine!(loaded.engine, lm => chat_with(Rc::new(lm), &args))
}

fn chat_with<B: Backend>(lm: Rc<LanguageModel<B>>, args: &ChatArgs) -> CliResult {
    let options = generate_options(&lm, repo_of(&args.repo), &args.generation)?;
    let mut session = Session::new(Rc::clone(&lm))?;
    let mut history = Vec::new();
    let system = args.generation.system.as_ref().map(ChatMessage::system);
    history.extend(system.clone());
    eprintln!("type a message; /reset clears the conversation, /exit quits");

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
            Input::Help => eprintln!("/reset clears the conversation, /exit quits"),
            Input::Reset => {
                history.clear();
                history.extend(system.clone());
                session.reset();
                eprintln!("(conversation cleared)");
            }
            Input::Message(text) => {
                history.push(ChatMessage::user(text));
                let mut generation = session.chat(&history, options.clone())?;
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
    }
}
