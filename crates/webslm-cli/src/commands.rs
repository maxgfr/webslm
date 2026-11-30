//! `search`, `pull`, `ls`, `rm`, `info` and command dispatch.

use std::path::Path;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::hub::{
    self, ModelInfo, RepoRef, SearchFilter, check_compatibility, estimate_memory, format_bytes,
    format_count,
};
use webslm_core::{LocalDirSource, ModelConfig, WeightFormat};
use webslm_hub::{Cache, HubClient};
use webslm_models::supported_model_types;

use crate::args::{Cli, Command, InfoArgs, PullArgs, RmArgs, SearchArgs};
use crate::model::{is_local, pull_with_progress};
use crate::{CliError, CliResult, configure_threads, generate, serve};

/// Runs a parsed command line.
pub fn dispatch(cli: Cli) -> CliResult {
    match cli.command {
        Command::Search(args) => search(args),
        Command::Pull(args) => pull(args),
        Command::Ls => ls(),
        Command::Rm(args) => rm(args),
        Command::Info(args) => info(args),
        Command::Run(args) => {
            configure_threads(cli.threads)?;
            generate::run(args)
        }
        Command::Chat(args) => {
            configure_threads(cli.threads)?;
            generate::chat(args)
        }
        Command::Serve(args) => {
            configure_threads(cli.threads)?;
            serve::run_cli(args)
        }
    }
}

fn gated_label(info: &ModelInfo) -> &'static str {
    match info.gated {
        hub::Gated::No => "",
        hub::Gated::Auto => "gated",
        hub::Gated::Manual => "gated (manual)",
    }
}

/// `webslm search`.
fn search(args: SearchArgs) -> CliResult {
    let client = HubClient::from_env();
    // Ask for more than needed: incompatible repos are filtered out here.
    let fetch = if args.all {
        args.limit
    } else {
        (args.limit * 5).clamp(50, 500)
    };
    let models = client.search(&args.query, fetch)?;
    let filter = SearchFilter {
        max_params: Some(args.max_params),
        include_unsupported: args.all,
        limit: args.limit,
    };
    let hits = hub::filter_search(models, supported_model_types(), &filter);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&hits)?);
        return Ok(());
    }
    if hits.is_empty() {
        eprintln!(
            "no compatible model found for `{}` under {} parameters (try --all to see why)",
            args.query,
            format_count(args.max_params)
        );
        return Ok(());
    }
    let width = hits
        .iter()
        .map(|h| h.info.id.len())
        .max()
        .unwrap_or(10)
        .max(10);
    println!(
        "{:width$}  {:>7}  {:>10}  {:>10}  {:>10}  {:>9}  NOTES",
        "MODEL", "PARAMS", "SIZE", "RAM Q8", "RAM Q4", "DOWNLOADS"
    );
    let opt = |v: Option<u64>, f: fn(u64) -> String| v.map_or_else(|| "-".to_owned(), f);
    for hit in &hits {
        let mut notes = Vec::new();
        if !gated_label(&hit.info).is_empty() {
            notes.push(gated_label(&hit.info).to_owned());
        }
        notes.extend(hit.compatibility.problems.iter().cloned());
        notes.extend(
            hit.compatibility
                .notes
                .iter()
                .filter(|n| !n.starts_with("gated"))
                .cloned(),
        );
        if let Some(t) = &hit.info.model_type
            && hit.compatibility.is_supported()
        {
            notes.insert(0, t.clone());
        }
        println!(
            "{:width$}  {:>7}  {:>10}  {:>10}  {:>10}  {:>9}  {}",
            hit.info.id,
            opt(hit.info.parameters, format_count),
            opt(hit.weights_bytes, format_bytes),
            opt(hit.memory_q8, format_bytes),
            opt(hit.memory_q4, format_bytes),
            opt(hit.info.downloads, format_count),
            notes.join("; ")
        );
    }
    Ok(())
}

/// `webslm pull`.
fn pull(args: PullArgs) -> CliResult {
    let reference: RepoRef = args.repo.parse()?;
    let cache = Cache::from_env()?;
    let snapshot = pull_with_progress(&cache, &reference)?;
    let parameters = checkpoint_parameters(&snapshot.dir).ok();
    if let Some(n) = parameters {
        println!(
            "{}: {} parameters, ~{} of memory in {}",
            reference.repo,
            format_count(n),
            format_bytes(estimate_memory(n, args.quant)),
            args.quant
        );
    }
    Ok(())
}

/// `webslm ls`.
fn ls() -> CliResult {
    let cache = Cache::from_env()?;
    let models = cache.list()?;
    if models.is_empty() {
        eprintln!("no models in {}", cache.root().display());
        return Ok(());
    }
    let width = models
        .iter()
        .map(|m| m.repo.len())
        .max()
        .unwrap_or(10)
        .max(10);
    println!(
        "{:width$}  {:12}  {:>10}  REVISIONS",
        "MODEL", "COMMIT", "SIZE"
    );
    for model in &models {
        for snapshot in &model.snapshots {
            let mut revisions: Vec<&str> = model
                .refs
                .iter()
                .filter(|(_, sha)| *sha == snapshot.sha)
                .map(|(r, _)| r.as_str())
                .collect();
            if snapshot.manifest.is_none() {
                revisions.push("(incomplete)");
            }
            println!(
                "{:width$}  {:12}  {:>10}  {}",
                model.repo,
                &snapshot.sha[..12],
                format_bytes(snapshot.bytes),
                revisions.join(", ")
            );
        }
    }
    let total: u64 = models.iter().map(|m| m.bytes()).sum();
    eprintln!("{} in {}", format_bytes(total), cache.root().display());
    Ok(())
}

/// `webslm rm`.
fn rm(args: RmArgs) -> CliResult {
    let reference: RepoRef = args.repo.parse()?;
    let cache = Cache::from_env()?;
    match cache.remove(&reference.repo)? {
        Some(bytes) => {
            println!("removed {} ({})", reference.repo, format_bytes(bytes));
            Ok(())
        }
        None => Err(format!("{} is not in the cache", reference.repo).into()),
    }
}

/// Total parameter count of the safetensors files in `dir`, from their
/// headers.
fn checkpoint_parameters(dir: &Path) -> CliResult<u64> {
    let checkpoint = pollster::block_on(Checkpoint::open(LocalDirSource::new(dir)))?;
    Ok(checkpoint
        .shards()
        .iter()
        .flat_map(|s| s.header.tensors.values())
        .map(|t| t.shape.iter().product::<usize>() as u64)
        .sum())
}

/// Prints the `config.json` summary lines.
fn print_config(config: &ModelConfig) {
    println!("  model_type     {}", config.model_type);
    if !config.architectures.is_empty() {
        println!("  architectures  {}", config.architectures.join(", "));
    }
    match config.text() {
        Ok(text) => {
            println!(
                "  layers         {} (hidden {}, {} heads, {} kv heads, head dim {})",
                text.num_hidden_layers,
                text.hidden_size,
                text.num_attention_heads,
                text.num_key_value_heads,
                text.head_dim()
            );
            let mut extras = Vec::new();
            if let Some(v) = text.vocab_size {
                extras.push(format!("vocabulary {v}"));
            }
            if let Some(c) = text.max_position_embeddings {
                extras.push(format!("max context {c}"));
            }
            if text.tie_word_embeddings == Some(true) {
                extras.push("tied embeddings".to_owned());
            }
            if !extras.is_empty() {
                println!("  model          {}", extras.join(", "));
            }
        }
        Err(e) => println!("  config         {e}"),
    }
}

fn print_memory(parameters: u64) {
    println!(
        "  memory (est.)  q8 {}, q4 {}, f32 {}",
        format_bytes(estimate_memory(parameters, WeightFormat::Q8_0)),
        format_bytes(estimate_memory(parameters, WeightFormat::Q4_0)),
        format_bytes(estimate_memory(parameters, WeightFormat::F32)),
    )
}

fn print_support(model_type: &str, problems: &[String]) {
    if problems.is_empty() {
        println!("  supported      yes");
    } else {
        println!("  supported      no: {}", problems.join("; "));
    }
    if !supported_model_types().contains(&model_type) {
        println!(
            "  (webslm runs model_type {})",
            supported_model_types().join(", ")
        );
    }
}

/// `webslm info`: from a local directory or the cache when possible,
/// otherwise from the Hub API and `config.json` only (no weights).
fn info(args: InfoArgs) -> CliResult {
    let local_dir = if is_local(&args.repo) {
        Some((args.repo.clone(), Path::new(&args.repo).to_path_buf(), None))
    } else {
        let reference: RepoRef = args.repo.parse()?;
        let cache = Cache::from_env()?;
        cache
            .snapshot(&reference)
            .map(|s| (reference.repo.clone(), s.dir.clone(), Some(s)))
    };
    if let Some((name, dir, snapshot)) = local_dir {
        let config = ModelConfig::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        match &snapshot {
            Some(s) => println!(
                "{name} @ {} (cached in {})",
                &s.manifest.sha[..12],
                dir.display()
            ),
            None => println!("{name} (local directory {})", dir.display()),
        }
        print_config(&config);
        let mut problems = Vec::new();
        if !supported_model_types().contains(&config.model_type.as_str()) {
            problems.push(format!(
                "model_type `{}` is not supported yet",
                config.model_type
            ));
        }
        match checkpoint_parameters(&dir) {
            Ok(n) => {
                println!("  parameters     {}", format_count(n));
                print_memory(n);
            }
            Err(e) => problems.push(e.to_string()),
        }
        if let Some(s) = &snapshot {
            println!(
                "  files          {} files, {}",
                s.manifest.files.len(),
                format_bytes(s.manifest.bytes())
            );
        }
        print_support(&config.model_type, &problems);
        return Ok(());
    }

    let reference: RepoRef = args.repo.parse()?;
    let client = HubClient::from_env();
    let info = client.model_info(&reference.repo, reference.revision())?;
    let sha = info.sha.clone().unwrap_or_default();
    println!(
        "{} @ {} (not cached; `webslm pull {reference}` downloads it)",
        info.id,
        &sha[..sha.len().min(12)]
    );
    match client
        .read_file(&reference.repo, &sha, "config.json")
        .map_err(CliError::from)
        .and_then(|bytes| Ok(ModelConfig::from_slice(&bytes)?))
    {
        Ok(config) => print_config(&config),
        Err(e) if matches!(e.downcast_ref(), Some(webslm_hub::HubError::Gated { .. })) => {
            println!("  config         not readable without access (gated)")
        }
        Err(e) => println!("  config         {e}"),
    }
    if let Some(n) = info.parameters {
        let dtypes: Vec<&str> = info
            .parameters_by_dtype
            .keys()
            .map(String::as_str)
            .collect();
        println!(
            "  parameters     {} ({})",
            format_count(n),
            dtypes.join(", ")
        );
        print_memory(n);
    }
    if let Some(files) = &info.files {
        let names: Vec<String> = files.iter().map(|f| f.name.clone()).collect();
        if let Ok((metadata, weights)) = hub::needed_files(&names) {
            let mut wanted = metadata;
            match weights {
                hub::WeightFiles::Files(f) => wanted.extend(f),
                hub::WeightFiles::FromIndex => wanted.extend(
                    files
                        .iter()
                        .filter(|f| !f.name.contains('/') && f.name.ends_with(".safetensors"))
                        .map(|f| f.name.clone()),
                ),
            }
            let bytes: u64 = files
                .iter()
                .filter(|f| wanted.contains(&f.name))
                .filter_map(|f| f.size)
                .sum();
            println!(
                "  download       {} files, {}",
                wanted.len(),
                format_bytes(bytes)
            );
        }
    }
    if info.gated.is_gated() {
        println!("  gated          yes: accept the terms on huggingface.co and set HF_TOKEN");
    }
    let compatibility = check_compatibility(&info, supported_model_types(), None);
    print_support(
        info.model_type.as_deref().unwrap_or_default(),
        &compatibility.problems,
    );
    Ok(())
}
