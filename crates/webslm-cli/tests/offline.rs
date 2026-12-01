//! A model in the cache loads with the network off, and its converted
//! weights are cached on the first load and read back on the next.
//!
//! Runs the `webslm` binary against a cache built from
//! `fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct` (files linked into
//! a snapshot with its manifest and `refs/main`, as `webslm pull` leaves
//! them), with `WEBSLM_OFFLINE=1` and the Hub endpoint pointing at a closed
//! port: any request would fail. Skipped when the checkpoint is missing.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const REPO: &str = "test-org/smollm2-offline";
const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

fn checkpoint() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct");
    if dir.join("model.safetensors").is_file() {
        Some(dir)
    } else {
        eprintln!(
            "skipping: {} is missing; run `cargo xtask fixtures --download-only --models smollm2`",
            dir.display()
        );
        None
    }
}

fn link(from: &Path, to: &Path) {
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(from, to);
    #[cfg(not(unix))]
    let linked = std::fs::hard_link(from, to);
    if linked.is_err() {
        std::fs::copy(from, to).unwrap();
    }
}

/// A cache holding the checkpoint as `REPO@SHA`, with `main` pointing at it.
fn cache_with_model(checkpoint: &Path) -> PathBuf {
    cache_with_model_as(checkpoint, REPO, "offline")
}

/// A cache (named after `test`) holding the checkpoint as `repo_id@SHA`.
fn cache_with_model_as(checkpoint: &Path, repo_id: &str, test: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("webslm-{test}-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let repo = root.join(repo_id);
    let snapshot = repo.join(SHA);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), SHA).unwrap();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(checkpoint).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !entry.file_type().unwrap().is_file() {
            continue;
        }
        link(&entry.path(), &snapshot.join(&name));
        files.push(serde_json::json!({
            "name": name,
            "size": entry.metadata().unwrap().len(),
            "sha256": null,
            "blob_id": null,
        }));
    }
    let manifest = serde_json::json!({
        "repo": repo_id, "revision": "main", "sha": SHA, "files": files, "created_unix": 0,
    });
    std::fs::write(
        snapshot.join(".webslm-manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    root
}

fn webslm(cache: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_webslm"))
        .args(["--threads", "2"])
        .args(args)
        .env("WEBSLM_CACHE_DIR", cache)
        .env("WEBSLM_OFFLINE", "1")
        // Any request would fail: nothing listens on port 9.
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .env_remove("HF_HUB_OFFLINE")
        .env_remove("WEBSLM_QUANT_CACHE")
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn cached_models_load_offline_and_reuse_converted_weights() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    let cache = cache_with_model(&checkpoint);
    let run = [
        "run",
        REPO,
        "Hi",
        "--max-tokens",
        "4",
        "--device",
        "cpu",
        "--temperature",
        "0",
    ];

    let first = webslm(&cache, &run);
    let stderr = text(&first.stderr);
    assert!(first.status.success(), "{stderr}");
    assert!(stderr.contains("cached the converted weights"), "{stderr}");
    assert!(stderr.contains("memory (est.)"), "{stderr}");
    let quantized = cache
        .join(REPO)
        .join(SHA)
        .join("quantized/q8_0")
        .join(webslm_hub::QUANTIZED_FILE);
    assert!(quantized.is_file());

    // Second load: from the converted weights, same answer.
    let second = webslm(&cache, &run);
    let stderr = text(&second.stderr);
    assert!(second.status.success(), "{stderr}");
    assert!(!stderr.contains("cached the converted weights"), "{stderr}");
    assert_eq!(text(&second.stdout), text(&first.stdout));
    assert!(!text(&first.stdout).trim().is_empty());

    // `pull --quant` converts once, without the network.
    let pull = webslm(&cache, &["pull", REPO, "--quant", "q4"]);
    assert!(pull.status.success(), "{}", text(&pull.stderr));
    assert!(text(&pull.stdout).contains("cached the converted weights"));
    assert!(
        cache
            .join(REPO)
            .join(SHA)
            .join("quantized/q4_0_16")
            .join(webslm_hub::QUANTIZED_FILE)
            .is_file()
    );

    // Not in the cache, and Hub queries: refused, saying why.
    let missing = webslm(&cache, &["run", "test-org/missing", "Hi"]);
    assert!(!missing.status.success());
    assert!(
        text(&missing.stderr).contains("offline mode"),
        "{}",
        text(&missing.stderr)
    );
    let search = webslm(&cache, &["search", "qwen"]);
    assert!(!search.status.success());
    assert!(
        text(&search.stderr).contains("offline mode"),
        "{}",
        text(&search.stderr)
    );

    let _ = std::fs::remove_dir_all(&cache);
}

/// `run` and `chat` sample as the model card recommends for the models
/// webslm lists (SmolLM2's generation_config.json has no sampling settings:
/// greedy before), flags override it, and `--temperature 0` stays greedy.
#[test]
fn listed_models_sample_as_their_card_recommends() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    let listed = "HuggingFaceTB/SmolLM2-135M-Instruct";
    let cache = cache_with_model_as(&checkpoint, listed, "sampling");
    let run = |cache: &Path, repo: &str, extra: &[&str]| {
        let mut args = vec!["run", repo, "Hi", "--max-tokens", "4", "--device", "cpu"];
        args.extend_from_slice(extra);
        let output = webslm(cache, &args);
        let stderr = text(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let line = stderr
            .lines()
            .find_map(|l| l.strip_prefix("sampling: "))
            .unwrap_or_else(|| panic!("no sampling line: {stderr}"))
            .to_owned();
        (line, text(&output.stdout))
    };
    let (recommended, sampled) = run(&cache, listed, &["--seed", "3"]);
    assert_eq!(recommended, "temperature 0.2, top-p 0.9");
    let flags = ["--seed", "3", "--temperature", "0.2", "--top-p", "0.9"];
    let (explicit, same) = run(&cache, listed, &flags);
    assert_eq!(explicit, recommended);
    assert_eq!(same, sampled);
    let warmer = run(&cache, listed, &["--temperature", "0.7"]).0;
    assert_eq!(warmer, "temperature 0.7, top-p 0.9");
    assert_eq!(run(&cache, listed, &["--temperature", "0"]).0, "greedy");
    // Another repository of the same architecture keeps its own (empty)
    // generation_config.json: greedy.
    let copy = "test-org/smollm2-copy";
    let other = cache_with_model_as(&checkpoint, copy, "sampling-other");
    assert_eq!(run(&other, copy, &[]).0, "greedy");
    let _ = std::fs::remove_dir_all(&cache);
    let _ = std::fs::remove_dir_all(&other);
}
