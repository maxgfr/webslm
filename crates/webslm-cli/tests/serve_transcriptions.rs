//! `/v1/audio/transcriptions` and `/v1/audio/translations` of `webslm
//! serve` end to end: a real server on a random port with whisper-tiny,
//! called over HTTP with OpenAI's multipart form, against the transformers
//! golden (`fixtures/golden/whisper_tiny.json`).
//!
//! Needs `fixtures/cache/openai__whisper-tiny` (run `uv run
//! scripts/fixtures/make_audio_fixtures.py --download-only`); skipped with a
//! message otherwise.

use std::net::SocketAddr;
use std::path::PathBuf;

use serde_json::Value;
use webslm_cli::model::{Device, Quant};
use webslm_cli::serve::{ModelSpec, ServerOptions, start};

const ID: &str = "openai/whisper-tiny";
const BOUNDARY: &str = "webslm-test-boundary";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model_dir() -> Option<PathBuf> {
    let dir = root().join("fixtures/cache/openai__whisper-tiny");
    if dir.join("model.safetensors").is_file() {
        Some(dir)
    } else {
        eprintln!("skipping: {} is missing", dir.display());
        None
    }
}

/// The text transformers transcribes the clip to, in English.
fn golden_text() -> String {
    let golden: Value = serde_json::from_slice(
        &std::fs::read(root().join("fixtures/golden/whisper_tiny.json")).unwrap(),
    )
    .unwrap();
    let case = golden["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "en_transcribe")
        .unwrap();
    case["text"].as_str().unwrap().trim().to_owned()
}

/// A multipart body of `fields` and, when given, a `file` part.
fn form(fields: &[(&str, &str)], file: Option<(&str, &[u8])>) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    if let Some((filename, data)) = file {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serves_transcriptions() {
    let Some(dir) = model_dir() else {
        return;
    };
    let wav =
        std::fs::read(root().join("fixtures/audio/librispeech_1272-128104-0000.wav")).unwrap();
    let want = golden_text();
    let options = ServerOptions {
        addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        api_key: None,
        // `auto`: f32 for speech models.
        weight_format: Quant::Auto,
        activations: webslm_models::Activations::Quantized,
        max_concurrent: 2,
        context_length: None,
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: None,
        cors: false,
        device: Device::Cpu,
        allow_media_urls: false,
        speculative: webslm_models::Speculative::Off,
        prefix_cache: None,
    };
    let spec = ModelSpec {
        id: ID.to_owned(),
        dir,
        adapter: None,
        quantized_dir: None,
    };
    let server = start(vec![spec], options, std::future::pending())
        .await
        .unwrap();
    let base = format!("http://{}", server.addr);
    let client = reqwest::Client::new();
    let post = |route: &str, body: Vec<u8>| {
        client
            .post(format!("{base}/v1/audio/{route}"))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={BOUNDARY}"),
            )
            .body(body)
            .send()
    };

    let models: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["transcription"], true);

    // json: the golden text, and the duration billed.
    let response = post(
        "transcriptions",
        form(
            &[("model", ID), ("language", "en")],
            Some(("clip.wav", &wav)),
        ),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["text"], want.as_str());
    assert_eq!(body["usage"]["type"], "duration");
    assert_eq!(body["usage"]["seconds"], 6);

    // text, without the model field (the only model answers).
    let response = post(
        "transcriptions",
        form(
            &[("response_format", "text"), ("language", "english")],
            Some(("clip.wav", &wav)),
        ),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.text().await.unwrap().trim(), want);

    // verbose_json: the detected language by name, the segments.
    let body: Value = post(
        "transcriptions",
        form(
            &[("response_format", "verbose_json")],
            Some(("clip.wav", &wav)),
        ),
    )
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert_eq!(body["task"], "transcribe");
    assert_eq!(body["language"], "english");
    assert_eq!(body["text"], want.as_str());
    assert_eq!(body["segments"].as_array().unwrap().len(), 1);
    assert_eq!(body["segments"][0]["start"], 0.0);
    assert!(body["duration"].as_f64().unwrap() > 5.0);

    // srt and vtt.
    let srt = post(
        "transcriptions",
        form(&[("response_format", "srt")], Some(("clip.wav", &wav))),
    )
    .await
    .unwrap()
    .text()
    .await
    .unwrap();
    assert!(srt.starts_with("1\n00:00:00,000 --> 00:00:"), "{srt}");
    let vtt = post(
        "transcriptions",
        form(&[("response_format", "vtt")], Some(("clip.wav", &wav))),
    )
    .await
    .unwrap()
    .text()
    .await
    .unwrap();
    assert!(vtt.starts_with("WEBVTT\n\n00:00:00.000 --> "), "{vtt}");

    // Translation into English (the clip is already English).
    let body: Value = post(
        "translations",
        form(
            &[("response_format", "verbose_json")],
            Some(("clip.wav", &wav)),
        ),
    )
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert_eq!(body["task"], "translate");
    assert!(!body["text"].as_str().unwrap().is_empty());

    // Errors: no file, a bad format, a bad language, not audio, not
    // multipart, chat on a speech model.
    for (body, param) in [
        (form(&[("model", ID)], None), "file"),
        (
            form(&[("response_format", "xml")], Some(("clip.wav", &wav))),
            "response_format",
        ),
        (
            form(&[("language", "klingon")], Some(("clip.wav", &wav))),
            "language",
        ),
        (
            form(&[], Some(("clip.wav", b"RIFF....not a wave file"))),
            "file",
        ),
    ] {
        let response = post("transcriptions", body).await.unwrap();
        assert_eq!(response.status(), 400);
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["param"], param, "{error}");
    }
    let response = client
        .post(format!("{base}/v1/audio/transcriptions"))
        .json(&serde_json::json!({"file": "clip.wav"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({"messages": [{"role": "user", "content": "Hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/v1/audio/transcriptions")
    );
    server.shutdown().await.unwrap();
}
