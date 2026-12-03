//! `/v1/embeddings` of `webslm serve` end to end: a real server on a random
//! port with all-MiniLM-L6-v2, called over HTTP with reqwest, against the
//! engine's own embeddings.
//!
//! Needs `fixtures/cache/sentence-transformers__all-MiniLM-L6-v2` (run
//! `uv run scripts/fixtures/make_encoder_fixtures.py --download-only
//! --models minilm`); skipped with a message otherwise.

use std::net::SocketAddr;
use std::path::PathBuf;

use base64::Engine as _;
use serde_json::{Value, json};
use webslm_cli::model::{Device, Quant};
use webslm_cli::serve::{ModelSpec, ServerOptions, start};
use webslm_core::{LocalDirSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{EmbedOptions, EncoderModel, LoadOptions};

const ID: &str = "sentence-transformers/all-MiniLM-L6-v2";
const TEXTS: [&str; 2] = ["The quick brown fox.", "A slow green turtle."];

fn model_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cache/sentence-transformers__all-MiniLM-L6-v2");
    if dir.join("model.safetensors").is_file() {
        Some(dir)
    } else {
        eprintln!("skipping: {} is missing", dir.display());
        None
    }
}

/// The engine's embeddings of [`TEXTS`] in f32, and their token counts.
fn expected(dir: &PathBuf) -> (Vec<Vec<f32>>, Vec<usize>) {
    let options = LoadOptions {
        weight_format: WeightFormat::F32,
        ..LoadOptions::default()
    };
    let model = pollster::block_on(EncoderModel::load(
        LocalDirSource::new(dir),
        CpuBackend,
        &options,
    ))
    .unwrap();
    let embeddings = pollster::block_on(model.embed(&TEXTS, &EmbedOptions::default())).unwrap();
    (
        embeddings.vectors().map(<[f32]>::to_vec).collect(),
        embeddings.tokens.clone(),
    )
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serves_embeddings() {
    let Some(dir) = model_dir() else {
        return;
    };
    let (want, tokens) = expected(&dir);
    let options = ServerOptions {
        addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        api_key: None,
        // `auto`: f32 for encoders.
        weight_format: Quant::Auto,
        activations: webslm_models::Activations::Quantized,
        max_concurrent: 2,
        context_length: None,
        // Ignored by encoders (no KV cache).
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: Some(webslm_models::KvEviction::new(64)),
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
    let post = |body: Value| {
        client
            .post(format!("{base}/v1/embeddings"))
            .json(&body)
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
    assert_eq!(models["data"][0]["embedding"], true);
    assert_eq!(models["data"][0]["dimensions"], 384);
    assert_eq!(models["data"][0]["context_length"], 256);

    // Floats, as the engine computes them.
    let response = post(json!({"model": ID, "input": TEXTS})).await.unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], ID);
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    for (i, entry) in data.iter().enumerate() {
        assert_eq!(entry["object"], "embedding");
        assert_eq!(entry["index"], i);
        assert_eq!(floats(&entry["embedding"]), want[i]);
    }
    let total: usize = tokens.iter().sum();
    assert_eq!(body["usage"]["prompt_tokens"], total);
    assert_eq!(body["usage"]["total_tokens"], total);

    // base64: the little-endian f32 bytes.
    let body: Value = post(json!({"input": TEXTS[1], "encoding_format": "base64"}))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(body["data"][0]["embedding"].as_str().unwrap())
        .unwrap();
    let decoded: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(decoded, want[1]);

    // Token ids embed like the text they encode.
    let model = pollster::block_on(EncoderModel::load(
        LocalDirSource::new(model_dir().unwrap()),
        CpuBackend,
        &LoadOptions {
            weight_format: WeightFormat::F32,
            ..LoadOptions::default()
        },
    ))
    .unwrap();
    let ids = model.tokenize(TEXTS[0]).unwrap();
    let body: Value = post(json!({"input": [ids]}))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(floats(&body["data"][0]["embedding"]), want[0]);

    // Errors: bad fields, the wrong length, chat on an encoder.
    for (request, param) in [
        (
            json!({"input": "x", "encoding_format": "int8"}),
            "encoding_format",
        ),
        (json!({"input": "x", "dimensions": 128}), "dimensions"),
        (json!({"input": []}), "input"),
    ] {
        let response = post(request.clone()).await.unwrap();
        assert_eq!(response.status(), 400, "{request}");
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["param"], param, "{request}");
    }
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "Hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/v1/embeddings")
    );
    server.shutdown().await.unwrap();
}
