//! `pull` against a local mock of the Hub: file selection, redirects,
//! resume after a dropped connection, integrity checks and the cache.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use sha1::Sha1;
use sha2::{Digest, Sha256};
use webslm_core::hub::RepoRef;
use webslm_hub::{
    Cache, HubClient, HubError, PullEvent, find_cached, pull, pull_file, resolve_offline,
};

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
const GGUF_Q8: &[u8] = b"GGUF q8 weights";
const GGUF_Q4: &[u8] = b"GGUF q4 weights";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn blob_id(content: &[u8]) -> String {
    let mut h = Sha1::new();
    h.update(format!("blob {}\0", content.len()).as_bytes());
    h.update(content);
    hex(&h.finalize())
}

#[derive(Default)]
struct Log {
    requests: Vec<(String, Option<String>)>,
    saw_authorization: bool,
    dropped_once: bool,
}

struct MockHub {
    url: String,
    log: Arc<Mutex<Log>>,
}

struct Files {
    config: Vec<u8>,
    tokenizer: Vec<u8>,
    weights: Vec<u8>,
    /// Serve corrupted weights.
    corrupt: bool,
}

fn respond(stream: &mut TcpStream, status: &str, headers: &[(&str, String)], body: &[u8]) {
    let mut head = format!("HTTP/1.1 {status}\r\nconnection: close\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
}

fn serve(listener: TcpListener, files: Arc<Files>, log: Arc<Mutex<Log>>) {
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { break };
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            continue;
        }
        let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
        let mut range = None;
        let mut range_end = None;
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).is_err() || header.trim().is_empty() {
                break;
            }
            let lower = header.to_ascii_lowercase();
            if lower.starts_with("authorization:") {
                log.lock().unwrap().saw_authorization = true;
            }
            if let Some(value) = lower.strip_prefix("range: bytes=") {
                let (from, end) = value.trim().split_once('-').unwrap_or((value.trim(), ""));
                range = from.parse::<usize>().ok();
                range_end = end.parse::<usize>().ok();
            }
        }
        log.lock()
            .unwrap()
            .requests
            .push((path.clone(), range.map(|r| r.to_string())));

        let resolve = format!("/Org/Model/resolve/{SHA}/");
        if path == "/api/models/Org/Model/revision/main?blobs=true" {
            let weights_sha = hex(&Sha256::digest(&files.weights));
            let json = serde_json::json!({
                "id": "Org/Model",
                "sha": SHA,
                "config": {"model_type": "llama"},
                "siblings": [
                    {"rfilename": "README.md", "size": 3},
                    {"rfilename": "config.json", "size": files.config.len(), "blobId": blob_id(&files.config)},
                    {"rfilename": "tokenizer.json", "size": files.tokenizer.len(), "blobId": blob_id(&files.tokenizer)},
                    {"rfilename": "model.safetensors", "size": files.weights.len(),
                     "lfs": {"sha256": weights_sha, "size": files.weights.len()}},
                    {"rfilename": "onnx/model.onnx", "size": 10}
                ]
            });
            let body = json.to_string();
            respond(
                &mut stream,
                "200 OK",
                &[("content-length", body.len().to_string())],
                body.as_bytes(),
            );
        } else if path == "/api/models/Org/Gguf/revision/main?blobs=true"
            || path == format!("/api/models/Org/Gguf/revision/{SHA}?blobs=true")
        {
            // A repository of GGUF files only.
            let json = serde_json::json!({
                "id": "Org/Gguf",
                "sha": SHA,
                "gguf": {"architecture": "llama", "total": 1000},
                "siblings": [
                    {"rfilename": "README.md", "size": 3},
                    {"rfilename": "m-Q4_K_M.gguf", "size": GGUF_Q4.len(), "blobId": blob_id(GGUF_Q4)},
                    {"rfilename": "m-Q8_0.gguf", "size": GGUF_Q8.len(), "blobId": blob_id(GGUF_Q8)}
                ]
            });
            let body = json.to_string();
            respond(
                &mut stream,
                "200 OK",
                &[("content-length", body.len().to_string())],
                body.as_bytes(),
            );
        } else if let Some(file) = path.strip_prefix(&format!("/Org/Gguf/resolve/{SHA}/")) {
            let body: &[u8] = match file {
                "m-Q4_K_M.gguf" => GGUF_Q4,
                "m-Q8_0.gguf" => GGUF_Q8,
                _ => b"",
            };
            respond(
                &mut stream,
                "200 OK",
                &[("content-length", body.len().to_string())],
                body,
            );
        } else if path == "/api/models/Org/Evil/revision/main?blobs=true"
            || path == "/api/models/Org/EvilSha/revision/main?blobs=true"
        {
            // A repository that tries to write outside the cache: a shard
            // name with `..`, or a commit that is a path.
            let sha = if path.contains("EvilSha") {
                "../../../escaped"
            } else {
                SHA
            };
            let json = serde_json::json!({
                "id": "Org/Evil",
                "sha": sha,
                "siblings": [
                    {"rfilename": "config.json"},
                    {"rfilename": "tokenizer.json"},
                    {"rfilename": "model.safetensors.index.json"}
                ]
            });
            let body = json.to_string();
            respond(
                &mut stream,
                "200 OK",
                &[("content-length", body.len().to_string())],
                body.as_bytes(),
            );
        } else if path.starts_with("/Org/Evil/") || path.starts_with("/Org/EvilSha/") {
            let body: &[u8] = if path.ends_with("index.json") {
                br#"{"weight_map": {"a": "../../../../escaped/evil.safetensors"}}"#
            } else {
                b"{}"
            };
            respond(
                &mut stream,
                "200 OK",
                &[("content-length", body.len().to_string())],
                body,
            );
        } else if path == "/api/models/Org/Missing/revision/main?blobs=true" {
            respond(
                &mut stream,
                "404 Not Found",
                &[
                    ("x-error-code", "RepoNotFound".to_owned()),
                    ("content-length", "0".to_owned()),
                ],
                b"",
            );
        } else if path == format!("{resolve}model.safetensors") {
            // LFS files redirect to a CDN.
            respond(
                &mut stream,
                "302 Found",
                &[
                    ("location", "/cdn/weights".to_owned()),
                    (
                        "x-linked-etag",
                        format!("\"{}\"", hex(&Sha256::digest(&files.weights))),
                    ),
                    ("x-linked-size", files.weights.len().to_string()),
                    ("content-length", "0".to_owned()),
                ],
                b"",
            );
        } else if path == "/cdn/weights" {
            let mut body = files.weights.clone();
            if files.corrupt {
                body[0] ^= 0xff;
            }
            let from = range.unwrap_or(0);
            if let Some(end) = range_end {
                // A bounded range (a header read), served as asked.
                respond(
                    &mut stream,
                    "206 Partial Content",
                    &[("content-length", (end + 1 - from).to_string())],
                    &body[from..=end],
                );
                continue;
            }
            let first_full_request = {
                let mut log = log.lock().unwrap();
                let first = !log.dropped_once && from == 0;
                log.dropped_once = true;
                first
            };
            if first_full_request {
                // Announce everything, send half, hang up.
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body[..body.len() / 2]);
                let _ = stream.flush();
                drop(stream);
                continue;
            }
            if from > 0 {
                respond(
                    &mut stream,
                    "206 Partial Content",
                    &[
                        ("content-length", (body.len() - from).to_string()),
                        (
                            "content-range",
                            format!("bytes {from}-{}/{}", body.len() - 1, body.len()),
                        ),
                    ],
                    &body[from..],
                );
            } else {
                respond(
                    &mut stream,
                    "200 OK",
                    &[("content-length", body.len().to_string())],
                    &body,
                );
            }
        } else if let Some(file) = path.strip_prefix(&resolve) {
            let body = match file {
                "config.json" => files.config.clone(),
                "tokenizer.json" => files.tokenizer.clone(),
                _ => {
                    respond(
                        &mut stream,
                        "404 Not Found",
                        &[("content-length", "0".to_owned())],
                        b"",
                    );
                    continue;
                }
            };
            respond(
                &mut stream,
                "200 OK",
                &[
                    ("etag", format!("\"{}\"", blob_id(&body))),
                    ("content-length", body.len().to_string()),
                ],
                &body,
            );
        } else {
            respond(
                &mut stream,
                "404 Not Found",
                &[("content-length", "0".to_owned())],
                b"",
            );
        }
    }
}

fn mock_hub(corrupt: bool) -> MockHub {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let files = Arc::new(Files {
        config: br#"{"model_type": "llama"}"#.to_vec(),
        tokenizer: br#"{"model": {}}"#.to_vec(),
        weights: (0..200_000u32).map(|i| (i % 251) as u8).collect(),
        corrupt,
    });
    let log = Arc::new(Mutex::new(Log::default()));
    let server_log = Arc::clone(&log);
    std::thread::spawn(move || serve(listener, files, server_log));
    MockHub { url, log }
}

fn temp_cache(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("webslm-pull-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn pulls_needed_files_with_resume_and_reuses_the_cache() {
    let hub = mock_hub(false);
    let root = temp_cache("ok");
    let cache = Cache::new(&root);
    let token = webslm_hub::Token::new("hf_test");
    let client = HubClient::new(&hub.url, token);
    let reference: RepoRef = "Org/Model".parse().unwrap();

    let mut events = Vec::new();
    let snapshot = pull(&client, &cache, &reference, &mut |e| {
        let tag = match e {
            PullEvent::Resolved { .. } => "resolved".to_owned(),
            PullEvent::Start { file, .. } => format!("start {file}"),
            PullEvent::Progress { .. } => return,
            PullEvent::Done { file } => format!("done {file}"),
            PullEvent::Retry { file, .. } => format!("retry {file}"),
        };
        events.push(tag);
    })
    .unwrap();

    assert_eq!(snapshot.dir, root.join("Org").join("Model").join(SHA));
    let names: Vec<&str> = snapshot
        .manifest
        .files
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    assert_eq!(
        names,
        ["config.json", "tokenizer.json", "model.safetensors"]
    );
    let weights = std::fs::read(snapshot.dir.join("model.safetensors")).unwrap();
    assert_eq!(weights.len(), 200_000);
    assert!(
        events.contains(&"retry model.safetensors".to_owned()),
        "{events:?}"
    );
    assert!(!snapshot.dir.join("model.safetensors.incomplete").exists());

    {
        let log = hub.log.lock().unwrap();
        // Only the needed files were requested, and the weights resumed
        // from where the dropped connection stopped.
        assert!(
            log.requests
                .iter()
                .all(|(p, _)| !p.contains("onnx") && !p.contains("README"))
        );
        assert!(
            log.requests
                .iter()
                .any(|(p, r)| p == "/cdn/weights" && r.as_deref() == Some("100000")),
            "{:?}",
            log.requests
        );
        // The token is only for huggingface.co.
        assert!(!log.saw_authorization);
    }

    // A second pull only asks the API and finds the snapshot.
    let before = hub.log.lock().unwrap().requests.len();
    let again = pull(&client, &cache, &reference, &mut |_| {}).unwrap();
    assert_eq!(again, snapshot);
    assert_eq!(hub.log.lock().unwrap().requests.len(), before + 1);

    // Offline: the ref recorded by the pull is enough.
    assert_eq!(resolve_offline(&cache, &reference).unwrap(), snapshot);
    assert_eq!(cache.read_ref("Org/Model", "main").as_deref(), Some(SHA));
    let listed = cache.list().unwrap();
    assert_eq!(listed.len(), 1);
    assert!(listed[0].bytes() >= 200_000);

    // Unknown repositories are reported as such.
    let missing: RepoRef = "Org/Missing".parse().unwrap();
    let err = pull(&client, &cache, &missing, &mut |_| {}).unwrap_err();
    assert!(matches!(err, HubError::RepoNotFound(_)), "{err}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn corrupted_downloads_are_rejected() {
    let hub = mock_hub(true);
    let root = temp_cache("corrupt");
    let cache = Cache::new(&root);
    let client = HubClient::new(&hub.url, None);
    let reference: RepoRef = "Org/Model".parse().unwrap();
    let err = pull(&client, &cache, &reference, &mut |_| {}).unwrap_err();
    assert!(matches!(err, HubError::Integrity { .. }), "{err}");
    // Nothing is marked complete, and no partial file is left behind.
    assert!(cache.snapshot(&reference).is_none());
    assert!(
        !root
            .join("Org/Model")
            .join(SHA)
            .join("model.safetensors.incomplete")
            .exists()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn reads_byte_ranges() {
    let hub = mock_hub(false);
    let client = HubClient::new(&hub.url, None);
    let weights: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    // Through the CDN redirect, which honours ranges.
    let bytes = client
        .read_range("Org/Model", SHA, "model.safetensors", 1000, 1008)
        .unwrap();
    assert_eq!(bytes, weights[1000..1008]);
    // A server that ignores the range sends the whole file.
    let bytes = client
        .read_range("Org/Model", SHA, "config.json", 2, 7)
        .unwrap();
    assert_eq!(bytes, br#"{"model_type": "llama"}"#[2..7]);
    assert!(
        client
            .read_range("Org/Model", SHA, "config.json", 5, 5)
            .is_err()
    );
    assert!(
        hub.log
            .lock()
            .unwrap()
            .requests
            .iter()
            .any(|(p, r)| p == "/cdn/weights" && r.as_deref() == Some("1000"))
    );
}

#[test]
fn pulls_one_gguf_file_at_a_time() {
    let hub = mock_hub(false);
    let root = temp_cache("gguf");
    let cache = Cache::new(&root);
    let client = HubClient::new(&hub.url, None);
    let reference: RepoRef = "Org/Gguf".parse().unwrap();
    let names = |snapshot: &webslm_hub::Snapshot| -> Vec<String> {
        let mut names: Vec<String> = snapshot
            .manifest
            .files
            .iter()
            .map(|f| f.name.clone())
            .collect();
        names.sort();
        names
    };

    // Without a file: the preferred one (Q8_0), nothing else.
    let snapshot = pull(&client, &cache, &reference, &mut |_| {}).unwrap();
    assert_eq!(names(&snapshot), ["m-Q8_0.gguf"]);
    assert_eq!(
        std::fs::read(snapshot.dir.join("m-Q8_0.gguf")).unwrap(),
        GGUF_Q8
    );
    // Another file joins the snapshot; the first stays.
    let snapshot = pull_file(
        &client,
        &cache,
        &reference,
        Some("m-Q4_K_M.gguf"),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(names(&snapshot), ["m-Q4_K_M.gguf", "m-Q8_0.gguf"]);
    let before = hub.log.lock().unwrap().requests.len();
    // Already there: only the revision is looked up.
    pull_file(
        &client,
        &cache,
        &reference,
        Some("m-Q8_0.gguf"),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(hub.log.lock().unwrap().requests.len(), before + 1);
    assert!(matches!(
        pull_file(&client, &cache, &reference, Some("other.gguf"), &mut |_| {}),
        Err(HubError::Core(_))
    ));
    let _ = std::fs::remove_dir_all(&root);
}

/// A second file pulled after the first one was cut short: the first is not
/// listed any more, and pulling it again repairs it.
#[test]
fn truncated_files_are_not_listed_and_are_pulled_again() {
    let hub = mock_hub(false);
    let root = temp_cache("truncated");
    let cache = Cache::new(&root);
    let client = HubClient::new(&hub.url, None);
    let reference: RepoRef = "Org/Gguf".parse().unwrap();
    let first = pull(&client, &cache, &reference, &mut |_| {}).unwrap();
    let path = first.dir.join("m-Q8_0.gguf");
    std::fs::write(&path, b"G").unwrap();
    assert!(resolve_offline(&cache, &reference).is_err());
    assert!(cache.list().unwrap()[0].snapshots[0].manifest.is_none());

    let q4 = Some("m-Q4_K_M.gguf");
    let second = pull_file(&client, &cache, &reference, q4, &mut |_| {}).unwrap();
    assert!(second.manifest.has("m-Q4_K_M.gguf") && !second.manifest.has("m-Q8_0.gguf"));

    let third = pull(&client, &cache, &reference, &mut |_| {}).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), GGUF_Q8);
    assert_eq!(third.manifest.files.len(), 2);
    let _ = std::fs::remove_dir_all(&root);
}

/// The file a repository runs does not depend on the one pulled first.
#[test]
fn the_default_gguf_file_does_not_depend_on_the_cache() {
    let hub = mock_hub(false);
    let root = temp_cache("default");
    let cache = Cache::new(&root);
    let client = HubClient::new(&hub.url, None);
    // Nothing listens there.
    let offline = HubClient::new("http://127.0.0.1:9", None);
    let reference: RepoRef = "Org/Gguf".parse().unwrap();
    let (q4, q8) = ("m-Q4_K_M.gguf", "m-Q8_0.gguf");
    assert!(find_cached(&client, &cache, &reference, None).is_none());
    pull_file(&client, &cache, &reference, Some(q4), &mut |_| {}).unwrap();

    // The named file runs from the cache, without a request.
    let requests = || hub.log.lock().unwrap().requests.len();
    let before = requests();
    let named = find_cached(&client, &cache, &reference, Some(q4)).unwrap();
    assert_eq!(named.note, None);
    assert!(find_cached(&client, &cache, &reference, Some(q8)).is_none());
    assert_eq!(requests(), before);

    // Without a name the repository runs Q8_0, which has to be pulled...
    assert!(find_cached(&client, &cache, &reference, None).is_none());
    // ... and when it cannot be, the note names both files.
    let choice = find_cached(&offline, &cache, &reference, None).unwrap();
    assert_eq!(choice.snapshot.manifest.gguf().as_deref(), Some(q4));
    let note = choice.note.unwrap();
    assert!(note.contains(q4) && note.contains(q8), "{note}");

    // A cache that never recorded the default asks once.
    std::fs::remove_dir_all(cache.repo_dir("Org/Gguf").join("defaults")).unwrap();
    let note = find_cached(&offline, &cache, &reference, None)
        .unwrap()
        .note;
    let note = note.unwrap();
    assert!(note.contains(q4) && !note.contains(q8), "{note}");
    assert!(find_cached(&client, &cache, &reference, None).is_none());

    let snapshot = pull(&client, &cache, &reference, &mut |_| {}).unwrap();
    assert_eq!(snapshot.manifest.gguf().as_deref(), Some(q8));
    let before = requests();
    for client in [&client, &offline] {
        let choice = find_cached(client, &cache, &reference, None).unwrap();
        assert_eq!(choice.snapshot.manifest.gguf().as_deref(), Some(q8));
        assert_eq!(choice.note, None);
    }
    assert_eq!(requests(), before);
    // A file that is gone does not take the other one with it.
    std::fs::remove_file(snapshot.dir.join(q8)).unwrap();
    let named = find_cached(&offline, &cache, &reference, Some(q4)).unwrap();
    assert_eq!(named.snapshot.manifest.gguf().as_deref(), Some(q4));
    let pulled = pull_file(&offline, &cache, &reference, Some(q4), &mut |_| {}).unwrap();
    assert!(!pulled.manifest.has(q8));
    assert!(find_cached(&offline, &cache, &reference, Some(q8)).is_none());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn hostile_repositories_cannot_write_outside_the_cache() {
    let hub = mock_hub(false);
    let parent = temp_cache("hostile");
    let cache = Cache::new(parent.join("cache"));
    let client = HubClient::new(&hub.url, None);
    for repo in ["Org/Evil", "Org/EvilSha"] {
        let reference: RepoRef = repo.parse().unwrap();
        let result = pull(&client, &cache, &reference, &mut |_| {});
        assert!(!parent.join("escaped").exists(), "{repo} left the cache");
        assert!(
            matches!(result, Err(HubError::Core(_))),
            "{repo}: {result:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&parent);
}
