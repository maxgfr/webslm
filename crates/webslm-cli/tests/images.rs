//! `webslm image` and `POST /v1/images/generations` on a tiny pipeline.
//!
//! The pipeline is the `one_step_tiny_decoder` case of
//! `fixtures/golden/diffusion_tiny.json` (a few thousand parameters, drawn
//! from the seeded rule of `scripts/fixtures/make_diffusion_fixtures.py`),
//! written to a temporary directory as a diffusers repository; its image
//! is compared with the one `diffusers` produced.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Value, json};
use webslm_cli::args::Quant;
use webslm_cli::model::Device;
use webslm_cli::serve::{ModelSpec, ServerOptions, start};
use webslm_core::WeightFormat;
use webslm_core::diffusion::{gaussian_noise, to_rgba};

#[derive(Deserialize)]
struct Tiny {
    shared_files: HashMap<String, Value>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    prompt: String,
    seed: u64,
    width: usize,
    height: usize,
    files: HashMap<String, Value>,
    tensors: HashMap<String, Vec<(String, Vec<usize>)>>,
    image: Vec<f32>,
}

fn fnv1a64(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A tensor's values, as the fixture script draws them.
fn fill(name: &str, shape: &[usize]) -> Vec<f32> {
    let g = gaussian_noise(fnv1a64(name), shape.iter().product());
    if shape.len() == 1 {
        let base = if name.ends_with(".weight") { 1.0 } else { 0.0 };
        g.iter().map(|v| base + 0.1 * v).collect()
    } else {
        let scale = (shape[1..].iter().product::<usize>() as f32).sqrt();
        g.iter().map(|v| v / scale).collect()
    }
}

fn safetensors(tensors: &[(String, Vec<usize>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape) in tensors {
        let start = data.len();
        data.extend(fill(name, shape).iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let json = serde_json::to_vec(&header).unwrap();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json);
    file.extend(data);
    file
}

/// Writes the tiny pipeline into a fresh directory named after `test`;
/// returns it with its case (prompt, seed, size and expected pixels).
fn tiny_pipeline(test: &str) -> (PathBuf, Case) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tiny: Tiny = serde_json::from_slice(
        &std::fs::read(root.join("fixtures/golden/diffusion_tiny.json")).unwrap(),
    )
    .unwrap();
    let case = tiny
        .cases
        .into_iter()
        .find(|c| c.name == "one_step_tiny_decoder")
        .unwrap();
    let dir = std::env::temp_dir().join(format!("webslm-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let write = |name: &str, bytes: &[u8]| {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    };
    for (name, value) in tiny.shared_files.iter().chain(&case.files) {
        match value {
            Value::String(s) => write(name, s.as_bytes()),
            v => write(name, &serde_json::to_vec(v).unwrap()),
        }
    }
    for (component, tensors) in &case.tensors {
        let file = if component == "text_encoder" {
            "text_encoder/model.safetensors".to_owned()
        } else {
            format!("{component}/diffusion_pytorch_model.safetensors")
        };
        write(&file, &safetensors(tensors));
    }
    (dir, case)
}

fn decode_png(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .unwrap()
        .to_rgba8();
    (image.width(), image.height(), image.into_raw())
}

/// The largest difference between two 8-bit images (rounding of values
/// that differ by f32 noise may flip by one).
fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn image_command_writes_the_png() {
    let (dir, case) = tiny_pipeline("image-cli");
    let out = dir.join("out.png");
    let output = Command::new(env!("CARGO_BIN_EXE_webslm"))
        .arg("image")
        .arg(&dir)
        .arg(&case.prompt)
        .arg("-o")
        .arg(&out)
        .args(["--seed", &case.seed.to_string()])
        .args(["--size", &format!("{}x{}", case.width, case.height)])
        .args(["--device", "cpu", "--quant", "f32", "--threads", "1"])
        .env("WEBSLM_OFFLINE", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains(&format!("seed {}", case.seed)), "{stderr}");
    let (w, h, rgba) = decode_png(&std::fs::read(&out).unwrap());
    assert_eq!((w as usize, h as usize), (case.width, case.height));
    assert!(max_diff(&rgba, &to_rgba(&case.image)) <= 1);

    // A size that is not a multiple of the latent scale is refused.
    let output = Command::new(env!("CARGO_BIN_EXE_webslm"))
        .arg("image")
        .arg(&dir)
        .arg("x")
        .args([
            "-o",
            out.to_str().unwrap(),
            "--size",
            "15",
            "--device",
            "cpu",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("multiples of"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serves_image_generations() {
    let (dir, case) = tiny_pipeline("image-serve");
    let options = ServerOptions {
        addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        api_key: None,
        weight_format: Quant::Format(WeightFormat::F32),
        activations: webslm_models::Activations::Quantized,
        max_concurrent: 1,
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
        id: "test/tiny-sd".to_owned(),
        dir: dir.clone(),
        adapter: None,
        quantized_dir: None,
    };
    let server = start(vec![spec], options, std::future::pending())
        .await
        .unwrap();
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
    assert_eq!(models["data"][0]["id"], "test/tiny-sd");
    assert_eq!(models["data"][0]["type"], "image");

    let size = format!("{}x{}", case.width, case.height);
    let response = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({
            "model": "tiny-sd", "prompt": case.prompt, "size": size,
            "seed": case.seed, "n": 2, "response_format": "b64_json"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["data"].as_array().unwrap().len(), 2);
    assert_eq!(body["size"], size.as_str());
    let png = |i: usize| {
        base64::engine::general_purpose::STANDARD
            .decode(body["data"][i]["b64_json"].as_str().unwrap())
            .unwrap()
    };
    let (w, h, first) = decode_png(&png(0));
    assert_eq!((w as usize, h as usize), (case.width, case.height));
    assert!(max_diff(&first, &to_rgba(&case.image)) <= 1);
    // The second image uses the next seed.
    assert_eq!(body["data"][1]["seed"], case.seed + 1);
    assert_ne!(decode_png(&png(1)).2, first);

    // `url` responses are refused with a clear 400.
    let response = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({"prompt": "x", "size": size, "response_format": "url"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["param"], "response_format");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("b64_json")
    );

    // Sizes the model cannot make, unknown models, text endpoints.
    let response = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({"prompt": "x", "size": "15x15"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let response = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({"prompt": "x", "model": "nope"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 404);
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "test/tiny-sd", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/v1/images/generations")
    );
    server.shutdown().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
