//! `webslm serve` end to end: a real server on a random port with
//! SmolLM2-135M-Instruct, called over HTTP with reqwest.
//!
//! Needs `fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct` (run
//! `cargo xtask fixtures --download-only --models smollm2`); skipped with a
//! message otherwise. Run in release mode for speed:
//! `cargo test --release -p webslm-cli --test serve`.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{Value, json};
use webslm_cli::model::{AdapterSpec, Device, Quant};
use webslm_cli::serve::{ModelSpec, RunningServer, ServerOptions, start};
use webslm_core::{ChatMessage, LocalDirSource, LoraAdapter, SamplingParams, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{
    AdapterMode, AdapterOptions, FinishReason, GenerateOptions, LanguageModel, LoadOptions, Session,
};

const KEY: &str = "test-key";
const QUESTION: &str = "What is the capital of France? Answer in one sentence.";
const MAX_TOKENS: usize = 24;

fn model_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct");
    if dir.join("model.safetensors").is_file() && dir.join("tokenizer.json").is_file() {
        Some(dir)
    } else {
        eprintln!(
            "skipping: {} is missing; run `cargo xtask fixtures --download-only --models smollm2`",
            dir.display()
        );
        None
    }
}

/// The LoRA adapter the fixture script makes for SmolLM2-135M, if present.
fn adapter_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cache/adapters/smollm2-lora-upper");
    if dir.join("adapter_model.safetensors").is_file() {
        Some(dir)
    } else {
        eprintln!(
            "skipping: {} is missing; run `cargo xtask fixtures --download-only --models smollm2_lora`",
            dir.display()
        );
        None
    }
}

/// What the engine answers directly, greedy: `(text, finish, prompt tokens,
/// generated tokens)`.
#[derive(Debug, Clone)]
struct Expected {
    text: String,
    finish: &'static str,
    prompt_tokens: usize,
    completion_tokens: usize,
}

fn engine_output(dir: PathBuf, chat: bool, adapter: Option<AdapterSpec>) -> Expected {
    engine_output_with(dir, chat, adapter, SamplingParams::greedy())
}

/// [`engine_output`] with other sampling settings.
fn engine_output_with(
    dir: PathBuf,
    chat: bool,
    adapter: Option<AdapterSpec>,
    sampling: SamplingParams,
) -> Expected {
    std::thread::spawn(move || {
        let adapter_mode = adapter
            .as_ref()
            .map_or(AdapterMode::default(), |spec| spec.mode);
        let adapter = adapter.map(|spec| {
            let lora =
                pollster::block_on(LoraAdapter::load(LocalDirSource::new(&spec.dir))).unwrap();
            AdapterOptions::new(lora).with_scale(spec.scale)
        });
        let options = LoadOptions {
            weight_format: WeightFormat::Q8_0,
            adapter,
            adapter_mode,
            ..LoadOptions::default()
        };
        let lm = pollster::block_on(LanguageModel::load(
            LocalDirSource::new(&dir),
            CpuBackend,
            &options,
        ))
        .unwrap();
        let mut session = Session::new(Rc::new(lm)).unwrap();
        let options = GenerateOptions {
            max_new_tokens: MAX_TOKENS,
            sampling,
            ..GenerateOptions::default()
        };
        let mut generation = if chat {
            session
                .chat(&[ChatMessage::user(QUESTION)], options)
                .unwrap()
        } else {
            session
                .complete("The capital of France is", true, options)
                .unwrap()
        };
        let mut text = String::new();
        while let Some(step) = pollster::block_on(generation.next()).unwrap() {
            text.push_str(&step.text);
        }
        let stats = generation.stats();
        Expected {
            text,
            finish: match generation.finish_reason().unwrap() {
                FinishReason::StopToken | FinishReason::StopString => "stop",
                _ => "length",
            },
            prompt_tokens: stats.prompt_tokens,
            completion_tokens: stats.generated_tokens,
        }
    })
    .join()
    .unwrap()
}

async fn start_server(
    dir: PathBuf,
    api_key: Option<&str>,
    adapter: Option<AdapterSpec>,
) -> RunningServer {
    let options = ServerOptions {
        addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        api_key: api_key.map(str::to_owned),
        weight_format: Quant::Format(WeightFormat::Q8_0),
        activations: webslm_models::Activations::Quantized,
        max_concurrent: 2,
        context_length: Some(1024),
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: None,
        cors: false,
        device: Device::Cpu,
        allow_media_urls: false,
        speculative: webslm_models::Speculative::Off,
        prefix_cache: None,
    };
    let spec = ModelSpec {
        id: "HuggingFaceTB/SmolLM2-135M-Instruct".to_owned(),
        dir,
        adapter,
        quantized_dir: None,
    };
    start(vec![spec], options, std::future::pending())
        .await
        .unwrap()
}

fn chat_body(stream: bool) -> Value {
    json!({
        "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "messages": [{"role": "user", "content": QUESTION}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": stream,
    })
}

/// Reads a server-sent event stream into its `data:` payloads.
async fn sse_events(response: reqwest::Response) -> Vec<String> {
    assert_eq!(response.status(), 200);
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let mut buffer = String::new();
    let mut events = Vec::new();
    let mut body = response.bytes_stream();
    while let Some(chunk) = body.next().await {
        buffer.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        while let Some(end) = buffer.find("\n\n") {
            let event: String = buffer.drain(..end + 2).collect();
            for line in event.lines() {
                if let Some(data) = line.strip_prefix("data:") {
                    events.push(data.trim_start().to_owned());
                }
            }
        }
    }
    events
}

/// Concatenated content, finish reason and usage of a chat stream.
fn read_chat_stream(events: &[String]) -> (String, String, Value) {
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let mut text = String::new();
    let mut finish = String::new();
    let mut usage = Value::Null;
    for (i, data) in events[..events.len() - 1].iter().enumerate() {
        let chunk: Value = serde_json::from_str(data).unwrap();
        assert_eq!(chunk["object"], "chat.completion.chunk");
        if i == 0 {
            assert_eq!(chunk["choices"][0]["delta"]["role"], "assistant");
        }
        if let Some(choice) = chunk["choices"].get(0) {
            text.push_str(choice["delta"]["content"].as_str().unwrap_or_default());
            if let Some(f) = choice["finish_reason"].as_str() {
                finish = f.to_owned();
            }
        }
        if !chunk["usage"].is_null() {
            usage = chunk["usage"].clone();
        }
    }
    (text, finish, usage)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serves_the_openai_api() {
    let Some(dir) = model_dir() else { return };
    let expected = engine_output(dir.clone(), true, None);
    let server = start_server(dir.clone(), Some(KEY), None).await;
    let base = format!("http://{}", server.addr);
    let client = reqwest::Client::new();
    let post = |path: &str, body: Value| {
        client
            .post(format!("{base}{path}"))
            .bearer_auth(KEY)
            .json(&body)
            .send()
    };

    // Health is open; /v1 needs the key.
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    let denied = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(denied.status(), 401);
    let error: Value = denied.json().await.unwrap();
    assert_eq!(error["error"]["code"], "invalid_api_key");
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["object"], "list");
    assert_eq!(
        models["data"][0]["id"],
        "HuggingFaceTB/SmolLM2-135M-Instruct"
    );
    assert_eq!(models["data"][0]["context_length"], 1024);
    assert_eq!(models["data"][0]["kv_cache"]["type"], "f32");
    assert!(models["data"][0]["kv_cache"]["budget"].is_null());
    assert!(
        models["data"][0]["device"]
            .as_str()
            .is_some_and(|d| d.starts_with("cpu (")),
        "{models}"
    );
    assert_eq!(server.models()[0].0, "HuggingFaceTB/SmolLM2-135M-Instruct");

    // Non-streaming chat: the engine's greedy answer.
    let response = post("/v1/chat/completions", chat_body(false))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], expected.text);
    assert_eq!(body["choices"][0]["finish_reason"], expected.finish);
    assert_eq!(body["usage"]["prompt_tokens"], expected.prompt_tokens);
    assert_eq!(
        body["usage"]["completion_tokens"],
        expected.completion_tokens
    );
    assert_eq!(
        body["usage"]["total_tokens"],
        expected.prompt_tokens + expected.completion_tokens
    );

    // Streaming chat: same text, usage on the last chunk.
    let events = sse_events(post("/v1/chat/completions", chat_body(true)).await.unwrap()).await;
    let (text, finish, usage) = read_chat_stream(&events);
    assert_eq!(text, expected.text);
    assert_eq!(finish, expected.finish);
    assert_eq!(usage["completion_tokens"], expected.completion_tokens);

    // stream_options.include_usage: a final chunk with empty choices.
    let mut body = chat_body(true);
    body["stream_options"] = json!({"include_usage": true});
    let events = sse_events(post("/v1/chat/completions", body).await.unwrap()).await;
    let last: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["prompt_tokens"], expected.prompt_tokens);

    // Two streams at once are interleaved and both correct.
    let (a, b) = tokio::join!(
        post("/v1/chat/completions", chat_body(true)),
        post("/v1/chat/completions", chat_body(true))
    );
    let (a, b) = tokio::join!(sse_events(a.unwrap()), sse_events(b.unwrap()));
    assert_eq!(read_chat_stream(&a).0, expected.text);
    assert_eq!(read_chat_stream(&b).0, expected.text);

    // Legacy completions, whole and streamed.
    let completion = engine_output(dir.clone(), false, None);
    let body = json!({
        "model": "SmolLM2-135M-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    });
    let whole: Value = post("/v1/completions", body.clone())
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(whole["object"], "text_completion");
    assert_eq!(whole["choices"][0]["text"], completion.text);
    assert_eq!(whole["choices"][0]["finish_reason"], completion.finish);
    let mut streamed = body;
    streamed["stream"] = json!(true);
    let events = sse_events(post("/v1/completions", streamed).await.unwrap()).await;
    let text: String = events[..events.len() - 1]
        .iter()
        .map(|e| {
            let chunk: Value = serde_json::from_str(e).unwrap();
            chunk["choices"][0]["text"].as_str().unwrap().to_owned()
        })
        .collect();
    assert_eq!(text, completion.text);

    // Errors in the OpenAI shape.
    let mut two = chat_body(false);
    two["n"] = json!(2);
    let response = post("/v1/chat/completions", two).await.unwrap();
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(error["error"]["param"], "n");
    let mut unknown = chat_body(false);
    unknown["model"] = json!("gpt-4o");
    let response = post("/v1/chat/completions", unknown).await.unwrap();
    assert_eq!(response.status(), 404);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["code"], "model_not_found");
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(KEY)
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let long = json!({
        "messages": [{"role": "user", "content": "word ".repeat(2000)}],
        "max_tokens": 4,
    });
    let response = post("/v1/chat/completions", long).await.unwrap();
    assert_eq!(response.status(), 400);

    // A dropped stream cancels its generation: the next request does not
    // wait for 1000 tokens.
    let mut endless = chat_body(true);
    endless["max_tokens"] = json!(1000);
    endless["messages"][0]["content"] = json!("Write a very long story about a dragon.");
    endless["temperature"] = json!(0.9);
    endless["seed"] = json!(1);
    let mut stream = post("/v1/chat/completions", endless)
        .await
        .unwrap()
        .bytes_stream();
    stream.next().await.unwrap().unwrap();
    drop(stream);
    let started = Instant::now();
    let mut short = chat_body(false);
    short["max_tokens"] = json!(2);
    // max_concurrent is 2: fill both slots so the request would queue
    // behind the dropped one if it were still running.
    let (x, y) = tokio::join!(
        post("/v1/chat/completions", short.clone()),
        post("/v1/chat/completions", short)
    );
    assert_eq!(x.unwrap().status(), 200);
    assert_eq!(y.unwrap().status(), 200);
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );

    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn open_server_and_unknown_routes() {
    let Some(dir) = model_dir() else { return };
    let server = start_server(dir, None, None).await;
    let base = format!("http://{}", server.addr);
    let client = reqwest::Client::new();
    // No key configured: no header needed, and `model` may be omitted.
    let body: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 3}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["usage"]["completion_tokens"], 3);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    let response = client
        .get(format!("{base}/v2/nothing"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 404);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["code"], "unknown_url");
    // Embeddings: a language model does not embed.
    let response = client
        .post(format!("{base}/v1/embeddings"))
        .json(&json!({"input": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["param"], "model");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not an embedding model")
    );
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serves_a_model_with_an_adapter() {
    let (Some(dir), Some(adapter_dir)) = (model_dir(), adapter_dir()) else {
        return;
    };
    // A strong scale, so the answer differs from the base model's.
    let adapter = AdapterSpec {
        id: "smollm2-lora-upper".to_owned(),
        dir: adapter_dir,
        scale: 4.0,
        mode: AdapterMode::Unmerged,
    };
    let base_answer = engine_output(dir.clone(), false, None);
    let expected = engine_output(dir.clone(), false, Some(adapter.clone()));
    assert_ne!(expected.text, base_answer.text);
    let server = start_server(dir, None, Some(adapter)).await;
    let base = format!("http://{}", server.addr);
    let client = reqwest::Client::new();

    let models: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let listed = &models["data"][0]["adapter"];
    assert_eq!(listed["id"], "smollm2-lora-upper");
    assert_eq!(listed["scale"], 4.0);
    assert_eq!(listed["rank"], 8);
    // q, v, gate, up and down of ten layers.
    assert_eq!(listed["modules"], 50);
    // Adapters run unmerged by default.
    assert_eq!(listed["mode"], "unmerged");

    let body: Value = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({"prompt": "The capital of France is", "max_tokens": MAX_TOKENS, "temperature": 0}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["choices"][0]["text"], expected.text);
    server.shutdown().await.unwrap();
}

/// A request that sets no sampling gets the settings SmolLM2's model card
/// recommends (its generation_config.json has none: greedy before);
/// `temperature: 0` stays greedy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recommended_sampling_by_default() {
    let Some(dir) = model_dir() else { return };
    let mut recommended = SamplingParams::greedy();
    recommended.temperature = 0.2;
    recommended.top_p = 0.9;
    recommended.seed = Some(3);
    let sampled = engine_output_with(dir.clone(), true, None, recommended);
    let greedy = engine_output(dir.clone(), true, None);
    let server = start_server(dir, None, None).await;
    let base = format!("http://{}", server.addr);
    let client = reqwest::Client::new();
    let ask = |extra: Value| {
        let mut body = chat_body(false);
        body.as_object_mut().unwrap().remove("temperature");
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&body);
        async move {
            let body: Value = request.send().await.unwrap().json().await.unwrap();
            body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_owned()
        }
    };
    assert_eq!(ask(json!({"seed": 3})).await, sampled.text);
    assert_eq!(ask(json!({"temperature": 0})).await, greedy.text);
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generation_controls() {
    let Some(dir) = model_dir() else { return };
    let expected = engine_output(dir.clone(), true, None);
    let server = start_server(dir, None, None).await;
    let base = format!("http://{}", server.addr);
    let client = reqwest::Client::new();
    let post = |path: &str, body: Value| client.post(format!("{base}{path}")).json(&body).send();

    // Log-probabilities: one entry per answer token, with alternatives; the
    // greedy token is the most likely one.
    let mut body = chat_body(false);
    body["logprobs"] = json!(true);
    body["top_logprobs"] = json!(3);
    let answer: Value = post("/v1/chat/completions", body)
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(answer["choices"][0]["message"]["content"], expected.text);
    let content = answer["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .clone();
    assert!(!content.is_empty());
    let tokens: String = content
        .iter()
        .map(|e| e["token"].as_str().unwrap())
        .collect();
    assert_eq!(tokens, expected.text);
    for entry in &content {
        let top = entry["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 3);
        assert_eq!(top[0]["token"], entry["token"]);
        assert!(entry["logprob"].as_f64().unwrap() <= 0.0);
        assert!(entry["bytes"].is_array());
    }

    // Streamed, each chunk carries the entries of its tokens.
    let mut body = chat_body(true);
    body["logprobs"] = json!(true);
    let events = sse_events(post("/v1/chat/completions", body).await.unwrap()).await;
    let (text, _, _) = read_chat_stream(&events);
    assert_eq!(text, expected.text);
    let streamed: usize = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str::<Value>(e).unwrap())
        .filter_map(|c| {
            c["choices"][0]["logprobs"]["content"]
                .as_array()
                .map(Vec::len)
        })
        .sum();
    assert_eq!(streamed, content.len());

    // Completions: `logprobs` is the number of alternatives.
    let completion: Value = post(
        "/v1/completions",
        json!({"prompt": "The capital of France is", "max_tokens": 5, "temperature": 0, "logprobs": 2}),
    )
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    let logprobs = &completion["choices"][0]["logprobs"];
    assert_eq!(logprobs["tokens"].as_array().unwrap().len(), 5);
    assert_eq!(logprobs["top_logprobs"][0].as_object().unwrap().len(), 2);
    assert_eq!(logprobs["text_offset"][0], 0);

    // `text_offset` is where a token starts in the decoded text, whether or
    // not that text was held back as the possible start of a stop string.
    let completion = |stop: Option<&str>, stream: bool| {
        post(
            "/v1/completions",
            json!({"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0,
                   "logprobs": 0, "stop": stop, "stream": stream}),
        )
    };
    let whole: Value = completion(None, false).await.unwrap().json().await.unwrap();
    let whole = &whole["choices"][0];
    let tokens: Vec<&str> = whole["logprobs"]["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    let starts: Vec<usize> = tokens
        .iter()
        .scan(0, |at, t| {
            Some(std::mem::replace(at, *at + t.chars().count()))
        })
        .collect();
    assert_eq!(whole["logprobs"]["text_offset"], json!(starts));
    // Three tokens start this stop string, which never completes.
    let stop = format!("{}\u{1}", tokens[2..5].concat());
    let held: Value = completion(Some(&stop), false)
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(held["choices"][0]["text"], whole["text"]);
    assert_eq!(held["choices"][0]["logprobs"], whole["logprobs"]);
    let events = sse_events(completion(Some(&stop), true).await.unwrap()).await;
    let streamed: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str::<Value>(e).unwrap())
        .filter(|c| c["choices"][0]["logprobs"].is_object())
        .flat_map(|c| {
            c["choices"][0]["logprobs"]["text_offset"]
                .as_array()
                .unwrap()
                .clone()
        })
        .collect();
    assert_eq!(json!(streamed), json!(starts));
    // When the stop string comes, whole or streamed, the tokens it is made
    // of have no log-probabilities: they are not in the text.
    let stop = tokens[2..5].concat();
    let cut: Value = completion(Some(&stop), false)
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cut = &cut["choices"][0];
    assert_eq!(cut["text"], tokens[..2].concat());
    assert_eq!(cut["logprobs"]["tokens"], json!(tokens[..2]));
    assert_eq!(cut["logprobs"]["text_offset"], json!(starts[..2]));
    let events = sse_events(completion(Some(&stop), true).await.unwrap()).await;
    let streamed: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str::<Value>(e).unwrap())
        .filter_map(|c| c["choices"][0]["logprobs"]["tokens"].as_array().cloned())
        .flatten()
        .collect();
    assert_eq!(json!(streamed), json!(tokens[..2]));

    // Offsets are in characters, as in OpenAI's API, not in bytes.
    let accented: Value = post(
        "/v1/completions",
        json!({"prompt": "é, à, é, à, é, à, é, à, é, à,", "max_tokens": 8, "temperature": 0,
               "logprobs": 0}),
    )
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    let accented = &accented["choices"][0];
    let text: Vec<char> = accented["text"].as_str().unwrap().chars().collect();
    assert!(text.iter().any(|c| !c.is_ascii()), "{accented}");
    let logprobs = &accented["logprobs"];
    for (token, at) in logprobs["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .zip(logprobs["text_offset"].as_array().unwrap())
    {
        let token: Vec<char> = token.as_str().unwrap().chars().collect();
        let at = at.as_u64().unwrap() as usize;
        assert!(text[at..].starts_with(&token), "{accented}");
    }

    // A stop string spanning tokens: the answer ends right before it.
    let cut = expected
        .text
        .find("France")
        .expect("reference mentions France");
    let mut body = chat_body(false);
    body["stop"] = json!(["Fra"]);
    let answer: Value = post("/v1/chat/completions", body)
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        answer["choices"][0]["message"]["content"],
        expected.text[..cut]
    );
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");

    // JSON schema output.
    let schema = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}, "is_capital": {"type": "boolean"}},
        "required": ["city", "is_capital"]
    });
    let answer: Value = post(
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Paris as JSON with city and is_capital."}],
            "max_tokens": 60,
            "temperature": 0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": schema}},
        }),
    )
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    let content = answer["choices"][0]["message"]["content"].as_str().unwrap();
    let value: Value = serde_json::from_str(content).unwrap();
    assert!(
        value["city"].is_string() && value["is_capital"].is_boolean(),
        "{content}"
    );

    // `json_object` mode, and an unsupported schema is a 400.
    let mut body = chat_body(false);
    body["max_tokens"] = json!(80);
    body["response_format"] = json!({"type": "json_object"});
    let answer: Value = post("/v1/chat/completions", body)
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let content = answer["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content.trim_start().starts_with('{'), "{content}");
    if answer["choices"][0]["finish_reason"] == "stop" {
        assert!(serde_json::from_str::<Value>(content).unwrap().is_object());
    }
    let mut body = chat_body(false);
    body["response_format"] =
        json!({"type": "json_schema", "json_schema": {"schema": {"anyOf": []}}});
    let response = post("/v1/chat/completions", body).await.unwrap();
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["param"], "response_format");

    // Seeded sampling is reproducible.
    let sampled = || {
        let mut body = chat_body(false);
        body["temperature"] = json!(1.0);
        body["seed"] = json!(42);
        body["presence_penalty"] = json!(0.5);
        post("/v1/chat/completions", body)
    };
    let a: Value = sampled().await.unwrap().json().await.unwrap();
    let b: Value = sampled().await.unwrap().json().await.unwrap();
    assert_eq!(a["choices"][0]["message"], b["choices"][0]["message"]);

    server.shutdown().await.unwrap();
}

/// A long system prompt for the prefix cache test (about 400 tokens).
fn long_system() -> String {
    "You are the support assistant of a small bakery in Lisbon. The bakery opens at seven \
in the morning and closes at seven in the evening, every day except Monday. It sells \
sourdough bread, rye bread, croissants, pastéis de nata, almond cakes and seasonal fruit \
tarts. Orders for birthday cakes must be placed three days in advance. "
        .repeat(4)
}

/// What the engine answers to `messages` directly, greedy, without any
/// cache.
fn engine_chat(dir: PathBuf, messages: Vec<ChatMessage>) -> String {
    std::thread::spawn(move || {
        let options = LoadOptions {
            weight_format: WeightFormat::Q8_0,
            context_length: Some(1024),
            ..LoadOptions::default()
        };
        let lm = pollster::block_on(LanguageModel::load(
            LocalDirSource::new(&dir),
            CpuBackend,
            &options,
        ))
        .unwrap();
        let mut session = Session::new(Rc::new(lm)).unwrap();
        let options = GenerateOptions {
            max_new_tokens: MAX_TOKENS,
            sampling: SamplingParams::greedy(),
            ..GenerateOptions::default()
        };
        let mut generation = session.chat(&messages, options).unwrap();
        let mut text = String::new();
        while let Some(step) = pollster::block_on(generation.next()).unwrap() {
            text.push_str(&step.text);
        }
        text
    })
    .join()
    .unwrap()
}

/// The in-memory prefix cache: a request whose system prompt an earlier
/// request computed loads it even when no pooled session holds it any
/// more, reports it in `usage.prompt_tokens_details.cached_tokens`, and
/// answers exactly what the engine answers without any cache.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shares_prompt_prefixes_across_requests() {
    let Some(dir) = model_dir() else { return };
    let system = long_system();
    let question = "Can I order a birthday cake for tomorrow?";
    let expected = engine_chat(
        dir.clone(),
        vec![ChatMessage::system(&system), ChatMessage::user(question)],
    );
    let options = ServerOptions {
        addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        api_key: None,
        weight_format: Quant::Format(WeightFormat::Q8_0),
        activations: webslm_models::Activations::Quantized,
        max_concurrent: 1,
        context_length: Some(1024),
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: None,
        cors: false,
        device: Device::Cpu,
        allow_media_urls: false,
        speculative: webslm_models::Speculative::Off,
        prefix_cache: Some(webslm_native::prefix::SharedStore::open(
            &webslm_native::prefix::StoreSpec::Memory(1 << 30),
        )),
    };
    let spec = ModelSpec {
        id: "HuggingFaceTB/SmolLM2-135M-Instruct".to_owned(),
        dir,
        adapter: None,
        quantized_dir: None,
    };
    let server = start(vec![spec], options, std::future::pending())
        .await
        .unwrap();
    let client = reqwest::Client::new();
    let base = format!("http://{}", server.addr);
    let ask = |system: String, user: &'static str| {
        let request = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": MAX_TOKENS,
                "temperature": 0,
            }))
            .send();
        async move {
            let response = request.await.unwrap();
            assert_eq!(response.status(), 200);
            response.json::<Value>().await.unwrap()
        }
    };
    let first = ask(system.clone(), "What time do you open?").await;
    assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    // Another conversation takes the only pooled session...
    let other = ask("You are terse.".to_owned(), "Hi").await;
    let prompt_tokens = other["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        other["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            < prompt_tokens
    );
    // ...so the system prompt comes from the prefix cache.
    let body = ask(system, question).await;
    let cached = body["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(cached >= 256, "{body}");
    assert_eq!(cached % 64, 0, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], expected);
    server.shutdown().await.unwrap();
}
