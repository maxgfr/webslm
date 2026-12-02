//! `webslm fit`: the memory of a checkpoint per weight format, whether it
//! fits the CPU and the GPU, and what `--quant auto --device auto` load.
//!
//! The rules (the machine measured with maxgfr/sift's `sift-core`, the
//! memory estimates, the `auto` choices) live in [`webslm_native::fit`],
//! shared with the Node addon, and are re-exported here.

use std::future::Future;
use std::ops::Range;

use serde::Serialize;
use serde_json::json;
use sift_core::platform::{MachineFacts, MemoryPressure};
use webslm_core::gguf::GgufSource;
use webslm_core::hub::{RepoRef, format_bytes, format_count, needed_files_for};
use webslm_core::{WeightFormat, WeightSource};
use webslm_hub::{Cache, HubClient, HubError};
use webslm_models::fit::{self, AUTO_FORMATS};
use webslm_models::{LoadOptions, MemoryEstimate, supported_model_types};

pub use webslm_native::fit::*;

use crate::CliResult;
use crate::args::FitArgs;
use crate::model::{open_gpu, open_source, resolve_local, split_gguf_arg};

/// Reads a Hub repository's files at one commit, with range requests for
/// the safetensors headers.
struct HubSource {
    client: HubClient,
    repo: String,
    sha: String,
}

impl WeightSource for HubSource {
    fn read(
        &self,
        file: &str,
        range: Option<Range<u64>>,
    ) -> impl Future<Output = webslm_core::Result<Vec<u8>>> {
        let result = match range {
            None => self.client.read_file(&self.repo, &self.sha, file),
            Some(r) => self
                .client
                .read_range(&self.repo, &self.sha, file, r.start, r.end),
        };
        std::future::ready(result.map_err(|e| match e {
            HubError::Http { status: 404, .. } => webslm_core::Error::NotFound {
                file: file.to_owned(),
            },
            other => webslm_core::Error::Read {
                file: file.to_owned(),
                reason: other.to_string(),
            },
        }))
    }
}

/// The machine, as `webslm fit` reports it.
#[derive(Debug, Clone, Serialize)]
struct MachineReport {
    ram_bytes: u64,
    available_bytes: Option<u64>,
    cgroup_limit_bytes: Option<u64>,
    memory_pressure: Option<MemoryPressure>,
    /// Measured read bandwidth, bytes per second.
    bandwidth_bytes_per_second: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct DeviceReport {
    target: Target,
    name: String,
    usable_bytes: Option<u64>,
    usable_source: String,
    max_buffer_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
struct FormatReport {
    format: String,
    weights_bytes: u64,
    kv_cache_bytes: u64,
    activations_bytes: u64,
    total_bytes: u64,
    decode_bytes_per_token: u64,
    devices: Vec<FormatOnDevice>,
}

#[derive(Debug, Clone, Serialize)]
struct FormatOnDevice {
    target: Target,
    fit: &'static str,
    /// Ceiling from the memory bandwidth (devices reading system memory).
    decode_tokens_per_second: Option<f64>,
    /// Longest context that fits (under 80% of the usable memory).
    max_context: Option<usize>,
}

/// `webslm fit`.
pub fn run(args: FitArgs) -> CliResult {
    let base = LoadOptions {
        context_length: args.context,
        kv_cache: args.kv.kv_cache(),
        kv_eviction: args.kv.kv_eviction(),
        ..LoadOptions::default()
    };
    let (name, estimates) = estimate_repo(&args.repo, args.file.as_deref(), &base)?;
    let text = estimates.config.text()?;
    let supported = supported_model_types().contains(&estimates.config.model_type.as_str());

    let facts = MachineFacts::collect();
    let bandwidth = if args.no_measure {
        None
    } else {
        sift_core::doctor::measure_read_bandwidth(sift_core::doctor::BANDWIDTH_BUF_BYTES, 3)
            .ok()
            .filter(|s| !s.is_implausible() && s.gb_per_sec > 0.0)
            .map(|s| s.gb_per_sec * 1e9)
    };
    let gpu = open_gpu();
    let mut devices = vec![(cpu_limits(&facts), crate::model::cpu_label())];
    if let Ok(gpu) = &gpu {
        let info = gpu.adapter_info();
        devices.push((
            gpu_limits(gpu),
            format!("{} ({:?})", info.name, info.backend),
        ));
    }
    // What `--device auto` considers, in its order.
    let auto_devices: Vec<DeviceLimits> = match &gpu {
        Ok(g) if auto_gpu_refusal(estimates.parameters, g).is_none() => {
            vec![devices[1].0.clone(), devices[0].0.clone()]
        }
        _ => vec![devices[0].0.clone()],
    };
    let auto_estimates: Vec<(WeightFormat, MemoryEstimate)> = AUTO_FORMATS
        .iter()
        .filter_map(|f| estimates.get(*f).map(|e| (*f, *e)))
        .collect();
    let chosen = plan(&auto_estimates, &auto_devices);
    let model_max = text.max_position_embeddings.unwrap_or(usize::MAX);

    let formats: Vec<FormatReport> = estimates
        .by_format
        .iter()
        .map(|(format, e)| FormatReport {
            format: format.to_string(),
            weights_bytes: e.weights,
            kv_cache_bytes: e.kv_cache,
            activations_bytes: e.activations,
            total_bytes: e.total(),
            decode_bytes_per_token: e.decode_bytes,
            devices: devices
                .iter()
                .map(|(d, _)| FormatOnDevice {
                    target: d.target,
                    fit: d.level(e).as_str(),
                    decode_tokens_per_second: bandwidth
                        .filter(|_| d.system_memory && d.level(e).loads())
                        .map(|b| fit::decode_tokens_per_second(e, b)),
                    max_context: d.usable.and_then(|u| fit::max_context(e, u, model_max)),
                })
                .collect(),
        })
        .collect();

    let machine = MachineReport {
        ram_bytes: facts.ram_bytes,
        available_bytes: facts.available_bytes,
        cgroup_limit_bytes: facts.cgroup_limit_bytes,
        memory_pressure: facts.memory_pressure,
        bandwidth_bytes_per_second: bandwidth,
    };
    let device_reports: Vec<DeviceReport> = devices
        .iter()
        .map(|(d, label)| DeviceReport {
            target: d.target,
            name: label.clone(),
            usable_bytes: d.usable,
            usable_source: d.source.clone(),
            max_buffer_bytes: d.max_buffer,
        })
        .collect();
    let recommendation = chosen.map(|c| {
        let device = &auto_devices[c.device];
        json!({
            "format": c.format.as_str(),
            "device": device.target,
            "fit": c.level.as_str(),
            "total_bytes": c.estimate.total(),
            "max_context": device.usable.and_then(|u| fit::max_context(&c.estimate, u, model_max)),
        })
    });

    if args.json {
        let doc = json!({
            "model": name,
            "model_type": estimates.config.model_type,
            "supported": supported,
            "parameters": estimates.parameters,
            "context_length": estimates.by_format.first().map(|(_, e)| e.context_length),
            "kv_layers": estimates.by_format.first().map(|(_, e)| kv_json(e)),
            "machine": machine,
            "devices": device_reports,
            "formats": formats,
            "recommendation": recommendation,
        });
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }

    let first = estimates.by_format[0].1;
    println!(
        "{name}: {}, {} parameters, KV cache sized for {} tokens",
        estimates.config.model_type,
        format_count(estimates.parameters),
        first.context_length
    );
    if !supported {
        println!(
            "  note: webslm does not run model_type `{}` yet ({})",
            estimates.config.model_type,
            supported_model_types().join(", ")
        );
    }
    println!("  KV cache       {}", describe_kv(&first));
    let pressure = match facts.memory_pressure {
        Some(p) if p.is_elevated() => format!(", memory pressure {p:?} (estimates are optimistic)"),
        _ => String::new(),
    };
    println!(
        "machine          {} RAM{}{}, memory bandwidth {}",
        format_bytes(facts.ram_bytes),
        facts
            .available_bytes
            .map(|a| format!(", {} available", format_bytes(a)))
            .unwrap_or_default(),
        pressure,
        bandwidth.map_or_else(
            || "not measured".to_owned(),
            |b| format!("{:.0} GB/s (measured)", b / 1e9)
        )
    );
    for (d, label) in &devices {
        println!(
            "  {:<14} {label}: {} ({}){}",
            d.target.as_str(),
            d.usable
                .map_or_else(|| "memory unknown".to_owned(), format_bytes),
            d.source,
            d.max_buffer
                .map(|m| format!(", buffers up to {}", format_bytes(m)))
                .unwrap_or_default()
        );
    }
    if let Err(e) = &gpu {
        println!("  gpu            none ({e})");
    }
    println!();
    print!(
        "{:<8} {:>10} {:>10} {:>10} {:>10}",
        "FORMAT", "WEIGHTS", "KV CACHE", "ACTIV.", "TOTAL"
    );
    for (d, _) in &devices {
        print!("  {:<22}", d.target.as_str().to_uppercase());
    }
    println!();
    for report in &formats {
        print!(
            "{:<8} {:>10} {:>10} {:>10} {:>10}",
            report.format,
            format_bytes(report.weights_bytes),
            format_bytes(report.kv_cache_bytes),
            format_bytes(report.activations_bytes),
            format_bytes(report.total_bytes)
        );
        for on in &report.devices {
            let speed = on
                .decode_tokens_per_second
                .map(|t| format!(" <= {t:.0} tok/s"))
                .unwrap_or_default();
            print!("  {:<22}", format!("{}{speed}", on.fit));
        }
        println!();
    }
    println!();
    match chosen {
        Some(c) => {
            let device = &auto_devices[c.device];
            let context = device
                .usable
                .and_then(|u| fit::max_context(&c.estimate, u, model_max))
                .map(|n| format!(", context up to {n} tokens"))
                .unwrap_or_default();
            println!(
                "auto: {} on the {} ({}{context}): what `webslm run` loads by default",
                c.format,
                device.target.as_str(),
                c.level.as_str()
            );
        }
        None => println!("auto: nothing fits this machine, even in 4 bits"),
    }
    if bandwidth.is_some() {
        println!(
            "tok/s are ceilings from the memory bandwidth (decoding reads every weight once per token)"
        );
    }
    Ok(())
}

fn describe_kv(e: &MemoryEstimate) -> String {
    let kv = &e.kv;
    let mut parts = Vec::new();
    let mut part = |layers: usize, what: &str, bytes: u64| {
        if layers > 0 {
            parts.push(format!("{layers} {what} {}", format_bytes(bytes)));
        }
    };
    part(
        kv.full_attention.layers,
        "full-attention",
        kv.full_attention.bytes,
    );
    part(
        kv.sliding_attention.layers,
        "sliding-window",
        kv.sliding_attention.bytes,
    );
    part(kv.conv.layers, "convolution", kv.conv.bytes);
    part(
        kv.linear_attention.layers,
        "linear-attention",
        kv.linear_attention.bytes,
    );
    format!(
        "{} ({}; {} per token)",
        format_bytes(e.kv_cache),
        parts.join(", "),
        format_bytes(e.kv_per_token)
    )
}

fn kv_json(e: &MemoryEstimate) -> serde_json::Value {
    let layers = |l: webslm_models::memory::KvLayers| json!({"layers": l.layers, "bytes": l.bytes});
    json!({
        "full_attention": layers(e.kv.full_attention),
        "sliding_attention": layers(e.kv.sliding_attention),
        "conv": layers(e.kv.conv),
        "linear_attention": layers(e.kv.linear_attention),
        "per_token_bytes": e.kv_per_token,
    })
}

/// Estimates `repo` (a local directory or GGUF file, a cached snapshot, or
/// the Hub without downloading the weights) in [`FIT_FORMATS`]. `file`
/// names the GGUF file of the repository to estimate.
fn estimate_repo(
    repo: &str,
    file: Option<&str>,
    base: &LoadOptions,
) -> CliResult<(String, Estimates)> {
    let path = std::path::Path::new(repo);
    let local = match file {
        Some(file) if path.is_dir() => Some(path.join(file)),
        _ => resolve_local(path),
    };
    if let Some(local) = local {
        let estimates =
            pollster::block_on(estimates_with(open_source(&local)?, &FIT_FORMATS, base))?;
        return Ok((repo.to_owned(), estimates));
    }
    let (repo, named) = split_gguf_arg(repo);
    let file = file.or(named);
    let reference: RepoRef = repo.parse()?;
    if let Some(snapshot) = Cache::from_env()?.snapshot(&reference) {
        let dir = match file {
            Some(file) => Some(snapshot.dir.join(file)).filter(|p| p.is_file()),
            None => resolve_local(&snapshot.dir),
        };
        if let Some(dir) = dir {
            let estimates =
                pollster::block_on(estimates_with(open_source(&dir)?, &FIT_FORMATS, base))?;
            return Ok((reference.repo.clone(), estimates));
        }
    }
    let client = HubClient::from_env();
    let info = client.model_info(&reference.repo, reference.revision())?;
    let sha = info
        .sha
        .clone()
        .ok_or_else(|| format!("the Hub did not resolve {reference} to a commit"))?;
    let names: Vec<String> = info
        .files
        .iter()
        .flatten()
        .map(|f| f.name.clone())
        .collect();
    let source = HubSource {
        client,
        repo: reference.repo.clone(),
        sha,
    };
    // A GGUF file (named, or the repository's only kind of weights) is
    // read by ranges like safetensors headers.
    let gguf = match needed_files_for(&names, file) {
        Ok((_, webslm_core::hub::WeightFiles::Files(files)))
            if files.len() == 1 && webslm_core::checkpoint::is_gguf_file(&files[0]) =>
        {
            Some(files[0].clone())
        }
        _ => None,
    };
    let estimates = match gguf {
        Some(file) => {
            let source = pollster::block_on(GgufSource::open(source, file))?;
            pollster::block_on(estimates_with(source, &FIT_FORMATS, base))?
        }
        None => pollster::block_on(estimates_with(source, &FIT_FORMATS, base))?,
    };
    Ok((reference.repo.clone(), estimates))
}
