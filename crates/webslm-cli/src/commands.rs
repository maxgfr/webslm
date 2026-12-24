//! `search`, `pull`, `ls`, `rm`, `info` and command dispatch.

use std::path::Path;

use webslm_core::hub::{
    self, ModelInfo, RepoRef, SearchFilter, check_compatibility, estimate_memory, format_bytes,
    format_count,
};
use webslm_core::{ModelConfig, WeightFormat, WeightSource};
use webslm_hub::{Cache, HubClient};
use webslm_models::{Activations, FitLevel, LoadOptions, supported_model_types};
use webslm_ops::Backend;

use crate::args::{Cli, Command, InfoArgs, PullArgs, Quant, RmArgs, SearchArgs};
use crate::model::{
    AUTO_GPU_MIN_PARAMETERS, Device, LoadRequest, Located, checkpoint_parameters,
    describe_quantized, find_cached, load, locate_file, open_gpu, open_source, pull_with_progress,
    resolve_local, split_gguf_arg, weights_path,
};
use crate::threads::ThreadChoice;
use crate::{CliError, CliResult, bench, configure_threads, generate, serve};

/// Runs a parsed command line.
pub fn dispatch(cli: Cli) -> CliResult {
    match cli.command {
        Command::Search(args) => search(args),
        Command::Pull(args) => {
            if args.quant.is_some() {
                configure_threads(cli.threads)?;
            }
            pull(args)
        }
        Command::Ls => ls(),
        Command::Rm(args) => rm(args),
        Command::Info(args) => {
            let threads = configure_threads(cli.threads)?;
            info(args, &threads)
        }
        Command::Run(args) => {
            configure_threads(cli.threads)?;
            generate::run(args)
        }
        Command::Image(args) => {
            configure_threads(cli.threads)?;
            crate::image::run(args)
        }
        Command::Chat(args) => {
            configure_threads(cli.threads)?;
            generate::chat(args)
        }
        Command::Serve(args) => {
            let threads = configure_threads(cli.threads)?;
            eprintln!("CPU threads: {} ({})", threads.threads, threads.reason);
            serve::run_cli(args)
        }
        Command::Bench(args) => {
            configure_threads(cli.threads)?;
            bench::run(args)
        }
        Command::Fit(args) => crate::fit::run(args),
        Command::Export(args) => {
            configure_threads(cli.threads)?;
            crate::export::run(args)
        }
        Command::Embed(args) => {
            configure_threads(cli.threads)?;
            crate::embed::run(args)
        }
        Command::Transcribe(args) => {
            configure_threads(cli.threads)?;
            crate::transcribe::run(args)
        }
        Command::Train(args) => {
            configure_threads(cli.threads)?;
            crate::train::run(args)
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
    let hits = hub::filter_search(models, webslm_models::architectures(), &filter);
    // Whether each model fits this machine's RAM, from its parameter count.
    let usable = crate::fit::cpu_usable(&sift_core::platform::MachineFacts::collect());
    let fits: Vec<String> = hits.iter().map(|hit| search_fit(hit, usable)).collect();
    if args.json {
        let mut json = serde_json::to_value(&hits)?;
        if let Some(list) = json.as_array_mut() {
            for (hit, fit) in list.iter_mut().zip(&fits) {
                hit["fit"] = serde_json::Value::from(fit.as_str());
            }
        }
        println!("{}", serde_json::to_string_pretty(&json)?);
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
        "{:width$}  {:>7}  {:>10}  {:>10}  {:>10}  {:>8}  {:>9}  NOTES",
        "MODEL", "PARAMS", "SIZE", "RAM Q8", "RAM Q4", "FIT", "DOWNLOADS"
    );
    let opt = |v: Option<u64>, f: fn(u64) -> String| v.map_or_else(|| "-".to_owned(), f);
    for (hit, fit) in hits.iter().zip(&fits) {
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
            "{:width$}  {:>7}  {:>10}  {:>10}  {:>10}  {:>8}  {:>9}  {}",
            hit.info.id,
            opt(hit.info.parameters, format_count),
            opt(hit.weights_bytes, format_bytes),
            opt(hit.memory_q8, format_bytes),
            opt(hit.memory_q4, format_bytes),
            fit,
            opt(hit.info.downloads, format_count),
            notes.join("; ")
        );
    }
    if usable.is_some() {
        eprintln!(
            "FIT: the estimate against this machine's RAM (`webslm fit <repo>` for the KV cache, the GPU and decode speed)"
        );
    }
    Ok(())
}

/// `fits`, `tight`, `q4 fits`, `q4 tight`, `too big` (or `-`) for a search
/// hit against `usable` bytes of RAM.
fn search_fit(hit: &hub::SearchHit, usable: Option<u64>) -> String {
    let (Some(usable), Some(q8)) = (usable, hit.memory_q8) else {
        return "-".to_owned();
    };
    let q8 = FitLevel::classify(q8, Some(usable));
    let q4 = hit.memory_q4.map(|q4| FitLevel::classify(q4, Some(usable)));
    match (q8, q4) {
        (FitLevel::Fits, _) => "fits".to_owned(),
        (_, Some(FitLevel::Fits)) => "q4 fits".to_owned(),
        (FitLevel::Tight, _) => "tight".to_owned(),
        (_, Some(FitLevel::Tight)) => "q4 tight".to_owned(),
        _ => "too big".to_owned(),
    }
}

/// `webslm pull`: downloads the files, and with `--quant` converts the
/// weights once and caches them, so the first run loads without
/// converting.
fn pull(args: PullArgs) -> CliResult {
    let (repo, named) = split_gguf_arg(&args.repo);
    let file = args.file.as_deref().or(named);
    let reference: RepoRef = repo.parse()?;
    let cache = Cache::from_env()?;
    let snapshot = pull_with_progress(&cache, &reference, file)?;
    let format = match args.quant {
        Some(Quant::Format(format)) => format,
        _ => WeightFormat::Q8_0,
    };
    let weights = weights_path(&snapshot, file);
    let parameters = checkpoint_parameters(&weights).ok();
    if let Some(n) = parameters {
        println!(
            "{}: {} parameters, ~{} of memory in {}",
            reference.repo,
            format_count(n),
            format_bytes(estimate_memory(n, format)),
            format
        );
    }
    if let Some(quant) = args.quant {
        let located = Located {
            id: reference.repo.clone(),
            dir: weights,
            snapshot: Some(snapshot),
        };
        let Some(quantized_dir) = located.quantized_root() else {
            return Ok(());
        };
        let loaded = load(&LoadRequest {
            dir: located.dir.clone(),
            format: quant,
            activations: Activations::Quantized,
            context_length: Some(16),
            kv_cache: Default::default(),
            kv_eviction: None,
            adapter: None,
            device: Device::Cpu,
            quantized_dir: Some(quantized_dir),
            deterministic: false,
            vision: true,
            mtp: false,
        })?;
        if let Some(note) = &loaded.note {
            println!("{note}");
        }
        match loaded.quantized.as_ref().and_then(describe_quantized) {
            Some(line) => println!("{line}"),
            None => println!("{} weights already cached", loaded.format),
        }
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
    if args.prefix_cache {
        let dir = args
            .prefix_cache_dir
            .or_else(webslm_native::prefix::default_dir)
            .ok_or("cannot find the cache directory; set WEBSLM_CACHE_DIR")?;
        let removed = webslm_native::prefix::DiskStore::new(&dir, 0).purge();
        println!(
            "removed {} prefix cache entries ({}) from {}",
            removed.entries,
            format_bytes(removed.bytes),
            dir.display()
        );
        return Ok(());
    }
    let Some(repo) = args.repo else {
        return Err("name a repository, or --prefix-cache".into());
    };
    let reference: RepoRef = repo.parse()?;
    if reference.revision.is_some() {
        return Err(format!(
            "webslm rm removes every revision of a repository: name it alone, `webslm rm {}`",
            reference.repo
        )
        .into());
    }
    let cache = Cache::from_env()?;
    match cache.remove(&reference.repo)? {
        Some(bytes) => {
            println!("removed {} ({})", reference.repo, format_bytes(bytes));
            Ok(())
        }
        None => Err(format!("{} is not in the cache", reference.repo).into()),
    }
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
        format_bytes(estimate_memory(parameters, WeightFormat::Q4)),
        format_bytes(estimate_memory(parameters, WeightFormat::F32)),
    )
}

fn print_support(model_type: &str, problems: &[String]) {
    if problems.is_empty() {
        println!("  supported      yes");
    } else {
        println!("  supported      no: {}", problems.join("; "));
    }
    if !supported_model_types().contains(&model_type)
        && !webslm_models::is_encoder_type(model_type)
        && !webslm_models::is_speech_type(model_type)
    {
        println!(
            "  (webslm runs model_type {}, embeds with {} and transcribes with {})",
            supported_model_types().join(", "),
            webslm_models::supported_encoder_types().join(", "),
            webslm_models::supported_speech_types().join(", ")
        );
    }
}

/// Prints the CPU and GPU webslm can run on and, for a model of
/// `parameters` parameters, where `--device auto` would run it.
fn print_devices(threads: &ThreadChoice, parameters: Option<u64>) {
    println!("devices");
    println!(
        "  cpu            {} kernels, {} threads ({})",
        webslm_cpu::CpuBackend.isa(),
        webslm_cpu::num_threads(),
        threads.reason
    );
    let gpu = open_gpu();
    match &gpu {
        Ok(gpu) => {
            let info = gpu.adapter_info();
            let limits = gpu.memory_limits();
            let budget = match (limits.budget, &limits.budget_source) {
                (Some(b), Some(source)) => format!("{} ({source})", format_bytes(b)),
                (Some(b), None) => format_bytes(b),
                _ => "unknown (wgpu does not report it for this adapter)".to_owned(),
            };
            let driver = [info.driver.as_str(), info.driver_info.as_str()]
                .into_iter()
                .filter(|d| !d.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let driver = if driver.is_empty() {
                String::new()
            } else {
                format!(", driver {driver}")
            };
            println!(
                "  gpu            {} ({:?}, {:?}{driver})",
                info.name, info.backend, info.device_type
            );
            println!(
                "                 memory budget {budget}, largest buffer {}",
                limits.max_buffer.map_or("-".to_owned(), format_bytes)
            );
        }
        Err(e) => println!("  gpu            none ({e})"),
    }
    if let Some(n) = parameters {
        let gpu_usable = gpu
            .as_ref()
            .is_ok_and(|g| g.adapter_info().device_type != webslm_gpu::wgpu::DeviceType::Cpu);
        let choice = if n <= AUTO_GPU_MIN_PARAMETERS {
            format!(
                "cpu (at most {} parameters run on the CPU)",
                format_count(AUTO_GPU_MIN_PARAMETERS)
            )
        } else if gpu_usable {
            "gpu (falls back to the CPU if the model does not fit)".to_owned()
        } else {
            "cpu (no hardware GPU)".to_owned()
        };
        println!("  --device auto  {choice}");
    }
}

/// The memory estimate line of a local checkpoint.
fn print_estimate(dir: &Path, format: WeightFormat) {
    let options = LoadOptions {
        weight_format: format,
        ..LoadOptions::default()
    };
    let Ok(source) = open_source(dir) else {
        return;
    };
    if let Ok(estimate) =
        pollster::block_on(webslm_models::memory::estimate_source(source, &options))
    {
        println!("  load (est.)    {format}: {}", estimate.describe());
    }
}

/// `webslm info`: from a local directory or the cache when possible,
/// otherwise from the Hub API and `config.json` only (no weights). Ends
/// with the devices.
fn info(args: InfoArgs, threads: &ThreadChoice) -> CliResult {
    let Some(repo) = args.repo.clone() else {
        print_devices(threads, None);
        return Ok(());
    };
    // `org/name/file.gguf` names a file of a repository, a path a local one.
    let (repo_part, named) = if Path::new(&repo).exists() {
        (repo.as_str(), None)
    } else {
        split_gguf_arg(&repo)
    };
    let file = args.file.as_deref().or(named);
    let local_dir = match resolve_local(Path::new(&repo)) {
        Some(dir) if file.is_none() => Some((repo.clone(), dir, None)),
        _ if Path::new(&repo).is_dir() => {
            let located = locate_file(&repo, file)?;
            Some((repo.clone(), located.dir, None))
        }
        _ => {
            let reference: RepoRef = repo_part.parse()?;
            let cache = Cache::from_env()?;
            find_cached(&cache, &reference, file)
                .map(|s| (reference.repo.clone(), weights_path(&s, file), Some(s)))
        }
    };
    if let Some((name, dir, snapshot)) = local_dir {
        let source = open_source(&dir)?;
        let config =
            ModelConfig::from_slice(&pollster::block_on(source.read("config.json", None))?)?;

        match &snapshot {
            Some(s) => println!(
                "{name} @ {} (cached in {})",
                &s.manifest.sha[..12],
                dir.display()
            ),
            None => println!("{name} (local {})", dir.display()),
        }
        if let crate::model::ModelSource::Gguf(gguf) = &source {
            println!(
                "  gguf           {} (architecture {}, version {})",
                gguf.file(),
                gguf.gguf().architecture().unwrap_or("?"),
                gguf.gguf().version
            );
        }
        print_config(&config);
        let mut problems = Vec::new();
        if !supported_model_types().contains(&config.model_type.as_str())
            && !webslm_models::is_encoder_type(&config.model_type)
            && !webslm_models::is_speech_type(&config.model_type)
            && webslm_models::family::family(&config.model_type).is_none()
        {
            problems.push(format!(
                "model_type `{}` is not supported yet",
                config.model_type
            ));
        }
        let parameters = match checkpoint_parameters(&dir) {
            Ok(n) => {
                println!("  parameters     {}", format_count(n));
                print_memory(n);
                if problems.is_empty() {
                    print_estimate(&dir, args.quant);
                }
                Some(n)
            }
            Err(e) => {
                problems.push(e.to_string());
                None
            }
        };
        if let Some(s) = &snapshot {
            println!(
                "  files          {} files, {}",
                s.manifest.files.len(),
                format_bytes(s.manifest.bytes())
            );
            let cached: Vec<&str> = WeightFormat::ALL
                .iter()
                .filter(|f| {
                    s.dir
                        .join("quantized")
                        .join(f.as_str())
                        .join(webslm_hub::QUANTIZED_FILE)
                        .is_file()
                })
                .map(|f| f.as_str())
                .collect();
            if !cached.is_empty() {
                println!("  converted      {} (cached)", cached.join(", "));
            }
        }
        print_support(&config.model_type, &problems);
        print_devices(threads, parameters);
        return Ok(());
    }

    let reference: RepoRef = repo_part.parse()?;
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
    if let Some(gguf) = &info.gguf {
        println!(
            "  gguf           architecture {}",
            gguf.architecture.as_deref().unwrap_or("?")
        );
    }
    if let Some(files) = &info.files {
        let names: Vec<String> = files.iter().map(|f| f.name.clone()).collect();
        if let Ok((metadata, weights)) = hub::needed_files_for(&names, file) {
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
    let compatibility = check_compatibility(&info, webslm_models::architectures(), None);
    print_support(
        info.model_type
            .as_deref()
            .or(info.gguf_model_type())
            .unwrap_or_default(),
        &compatibility.problems,
    );
    print_devices(threads, info.parameters);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rm_refuses_one_revision_of_a_repository() {
        // Only the whole repository can be removed: `@old` must not take the others with it.
        let error = rm(RmArgs {
            repo: Some("webslm-tests/none@old".to_owned()),
            prefix_cache: false,
            prefix_cache_dir: None,
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("webslm rm webslm-tests/none`"), "{error}");
    }
}
