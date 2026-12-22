//! Text-to-image pipelines against `diffusers`.
//!
//! `fixtures/golden/diffusion_tiny.json` (from
//! `scripts/fixtures/make_diffusion_fixtures.py --tiny`) holds tiny
//! pipelines whose weights are not stored: every tensor is drawn from a
//! seeded generator ([`fill`], the same rule as the script), so these tests
//! need no download and run everywhere. Each case checks, against the
//! `diffusers` pipeline started from the same initial latents:
//!
//! - the prompt's token ids (CLIP's BPE built from `vocab.json` and
//!   `merges.txt`), exactly;
//! - the final latents after the scheduler's steps (text encoder, UNet,
//!   classifier-free guidance, Euler / LCM updates), within `1e-4`
//!   relative to the largest latent (measured: below 2e-6 on the CPU and
//!   on Metal);
//! - the decoder's image (TAESD or the full VAE) from the reference's final
//!   latents, within `1e-4` of the largest value.
//!
//! The cases cover a one-step UNet without middle block and TAESD (the
//! SDXS layout), guidance over two steps with a middle block and the full
//! VAE, v-prediction over three steps, and an LCM UNet with its guidance
//! embedding and the noise LCM steps add.
//!
//! `fixtures/golden/diffusion_sdxs.json` (`--sdxs`) holds a 512x512 image of
//! `IDKiro/sdxs-512-dreamshaper` for a fixed prompt and seed, downsampled
//! to 128x128; `sdxs_matches_diffusers` (skipped when the checkpoint is not
//! in `fixtures/cache/`) compares the same downsampling of ours by PSNR.
//!
//! Every test runs on the CPU and, natively when a GPU adapter exists, on
//! WebGPU (f32 weights for the tiny cases; f16 for SDXS on the GPU).

use std::collections::HashMap;
use std::path::PathBuf;

use pollster::block_on;
use serde::Deserialize;
use serde_json::Value;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::diffusion::{gaussian_noise, sana_prompt};
use webslm_core::{FilesSource, LocalDirSource, Tokenizer, WeightFormat};
use webslm_cpu::CpuBackend;
#[cfg(not(target_arch = "wasm32"))]
use webslm_gpu::GpuBackend;
use webslm_models::blocks::Loader;
use webslm_models::diffusion::dc_ae::DcDecoder;
use webslm_models::diffusion::gemma::GemmaTextEncoder;
use webslm_models::diffusion::layers::Image;
use webslm_models::diffusion::sana::SanaTransformer;
use webslm_models::diffusion::to_channels_last;
use webslm_models::{
    DiffusionLoadOptions, DiffusionModel, ImageOptions, ImageProgress, ModelError,
};
use webslm_ops::Backend;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[derive(Deserialize)]
struct Tiny {
    shared_files: HashMap<String, Value>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    prompt: String,
    #[serde(default)]
    negative_prompt: String,
    seed: u64,
    steps: usize,
    guidance: f32,
    width: usize,
    height: usize,
    files: HashMap<String, Value>,
    tensors: HashMap<String, Vec<(String, Vec<usize>)>>,
    input_ids: Vec<u32>,
    /// Sana: the Gemma rows the transformer reads, and their values.
    #[serde(default)]
    rows: Vec<usize>,
    #[serde(default)]
    text_embeddings: Vec<f32>,
    latents: Vec<f32>,
    image: Vec<f32>,
}

fn fnv1a64(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The value of a tiny model's tensor, as the fixture script draws it:
/// 1-D weights `1 + 0.1 g`, other 1-D tensors `0.1 g`, matrices and
/// kernels `g / sqrt(fan_in)`, with `g = gaussian_noise(fnv1a64(name))`.
fn fill(name: &str, shape: &[usize]) -> Vec<f32> {
    let n = shape.iter().product();
    let g = gaussian_noise(fnv1a64(name), n);
    if shape.len() == 1 {
        if name.ends_with(".weight") {
            g.iter().map(|v| 1.0 + 0.1 * v).collect()
        } else {
            g.iter().map(|v| 0.1 * v).collect()
        }
    } else {
        let fan_in: usize = shape[1..].iter().product();
        let scale = (fan_in as f32).sqrt();
        g.iter().map(|v| v / scale).collect()
    }
}

/// A safetensors file of f32 tensors.
fn safetensors(tensors: &[(String, Vec<usize>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape) in tensors {
        let start = data.len();
        data.extend(fill(name, shape).iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let json = serde_json::to_vec(&header).unwrap();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json);
    file.extend(data);
    file
}

/// The files of a tiny pipeline. With `shards`, the text encoder is split
/// in two files listed by `model.safetensors.index.json`.
fn source(shared: &HashMap<String, Value>, case: &Case) -> FilesSource {
    source_with(shared, case, false)
}

fn source_with(shared: &HashMap<String, Value>, case: &Case, shards: bool) -> FilesSource {
    let mut files = FilesSource::new();
    for (name, value) in shared.iter().chain(&case.files) {
        let bytes = match value {
            Value::String(s) => s.as_bytes().to_vec(),
            v => serde_json::to_vec(v).unwrap(),
        };
        files.insert(name.clone(), bytes);
    }
    for (component, tensors) in &case.tensors {
        if component == "text_encoder" && shards {
            let (first, second) = tensors.split_at(tensors.len() / 2);
            let names = [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ];
            let mut map = serde_json::Map::new();
            for (part, name) in [first, second].into_iter().zip(names) {
                for (tensor, _) in part {
                    map.insert(tensor.clone(), Value::String(name.to_owned()));
                }
                files.insert(format!("text_encoder/{name}"), safetensors(part));
            }
            let index = serde_json::json!({"metadata": {}, "weight_map": map});
            files.insert(
                "text_encoder/model.safetensors.index.json".to_owned(),
                serde_json::to_vec(&index).unwrap(),
            );
            continue;
        }
        let file = if component == "text_encoder" {
            "text_encoder/model.safetensors".to_owned()
        } else {
            format!("{component}/diffusion_pytorch_model.safetensors")
        };
        files.insert(file, safetensors(tensors));
    }
    files
}

fn tiny() -> Tiny {
    golden_file("diffusion_tiny.json")
}

fn golden_file(name: &str) -> Tiny {
    let path = root().join("fixtures/golden").join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Largest difference relative to the largest reference magnitude.
fn relative_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0f32, f32::max)
        / scale
}

fn options(case: &Case) -> ImageOptions {
    ImageOptions {
        width: case.width,
        height: case.height,
        steps: case.steps,
        guidance: case.guidance,
        seed: case.seed,
        negative_prompt: case.negative_prompt.clone(),
    }
}

fn check_tiny<B: Backend + Clone>(backend: &B, label: &str) {
    let golden = tiny();
    for case in &golden.cases {
        let files = source(&golden.shared_files, case);
        let options_f32 = DiffusionLoadOptions::with_format(WeightFormat::F32);
        let model = block_on(DiffusionModel::load(
            &files,
            None::<&FilesSource>,
            backend.clone(),
            &options_f32,
        ))
        .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert_eq!(
            model.input_ids(&case.prompt).unwrap(),
            case.input_ids,
            "{}",
            case.name
        );
        let opts = options(case);
        let latents = block_on(model.denoise(&case.prompt, &opts, &mut |_| true)).unwrap();
        let err = relative_error(&latents, &case.latents);
        eprintln!("{label} {}: latents error {err:.2e}", case.name);
        assert!(err < 1e-4, "{label} {}: latents error {err}", case.name);

        let pixels = block_on(model.decode_values(&case.latents, case.width, case.height)).unwrap();
        let err = relative_error(&pixels, &case.image);
        eprintln!("{label} {}: image error {err:.2e}", case.name);
        assert!(err < 1e-4, "{label} {}: image error {err}", case.name);

        // The whole pipeline: RGBA of the right size, the same for the same
        // seed, different for another.
        let image = block_on(model.generate(&case.prompt, &opts, &mut |_| true)).unwrap();
        assert_eq!(image.rgba.len(), case.width * case.height * 4);
        let again = block_on(model.generate(&case.prompt, &opts, &mut |_| true)).unwrap();
        assert_eq!(image, again);
        let other = ImageOptions {
            seed: case.seed + 1,
            ..opts.clone()
        };
        let other = block_on(model.generate(&case.prompt, &other, &mut |_| true)).unwrap();
        assert_ne!(image.rgba, other.rgba);
    }
}

#[test]
fn tiny_pipelines_match_diffusers() {
    check_tiny(&CpuBackend, "cpu");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tiny_pipelines_match_diffusers_gpu() {
    match block_on(GpuBackend::new()) {
        Ok(gpu) => check_tiny(&gpu, "webgpu"),
        Err(e) => eprintln!("SKIPPED: no GPU ({e})"),
    }
}

/// Tiny Sana-Sprint pipelines (`diffusion_sana_tiny.json`): Gemma 2's
/// selected rows, the SCM steps of the transformer and the DC-AE decoder.
fn check_sana_tiny<B: Backend + Clone>(backend: &B, label: &str) {
    let golden = golden_file("diffusion_sana_tiny.json");
    for (i, case) in golden.cases.iter().enumerate() {
        // The first case loads a sharded text encoder.
        let files = source_with(&golden.shared_files, case, i == 0);
        let options_f32 = DiffusionLoadOptions::with_format(WeightFormat::F32);
        let model = block_on(DiffusionModel::load(
            &files,
            None::<&FilesSource>,
            backend.clone(),
            &options_f32,
        ))
        .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let info = model.info();
        assert_eq!(
            (info.decoder, info.default_steps, info.default_guidance),
            ("dc", 2, 4.5)
        );
        assert_eq!((info.size_multiple, info.default_size), (8, 32));
        assert_eq!(
            model.input_ids(&case.prompt).unwrap(),
            case.input_ids,
            "{}",
            case.name
        );
        let text = block_on(model.text_embeddings(&case.prompt)).unwrap();
        assert_eq!(text.len(), case.rows.len() * info.text_hidden);
        let err = relative_error(&text, &case.text_embeddings);
        eprintln!("{label} {}: text error {err:.2e}", case.name);
        assert!(err < 1e-4, "{label} {}: text error {err}", case.name);

        let opts = options(case);
        let latents = block_on(model.denoise(&case.prompt, &opts, &mut |_| true)).unwrap();
        let err = relative_error(&latents, &case.latents);
        eprintln!("{label} {}: latents error {err:.2e}", case.name);
        assert!(err < 1e-4, "{label} {}: latents error {err}", case.name);

        let pixels = block_on(model.decode_values(&case.latents, case.width, case.height)).unwrap();
        let err = relative_error(&pixels, &case.image);
        eprintln!("{label} {}: image error {err:.2e}", case.name);
        assert!(err < 1e-4, "{label} {}: image error {err}", case.name);

        let image = block_on(model.generate(&case.prompt, &opts, &mut |_| true)).unwrap();
        assert_eq!(image.rgba.len(), case.width * case.height * 4);
    }
}

#[test]
fn tiny_sana_matches_diffusers() {
    check_sana_tiny(&CpuBackend, "cpu");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tiny_sana_matches_diffusers_gpu() {
    match block_on(GpuBackend::new()) {
        Ok(gpu) => check_sana_tiny(&gpu, "webgpu"),
        Err(e) => eprintln!("SKIPPED: no GPU ({e})"),
    }
}

#[test]
fn progress_reports_phases_and_cancels() {
    let golden = tiny();
    let case = golden
        .cases
        .iter()
        .find(|c| c.steps > 1)
        .expect("a multi-step case");
    let files = source(&golden.shared_files, case);
    let model = block_on(DiffusionModel::load(
        &files,
        None::<&FilesSource>,
        CpuBackend,
        &DiffusionLoadOptions::default(),
    ))
    .unwrap();
    let mut seen = Vec::new();
    block_on(model.generate(&case.prompt, &options(case), &mut |p| {
        seen.push(p);
        true
    }))
    .unwrap();
    let mut expected = vec![ImageProgress::Encoding];
    expected.extend((0..case.steps).map(|step| ImageProgress::Denoising {
        step,
        steps: case.steps,
    }));
    expected.push(ImageProgress::Decoding);
    assert_eq!(seen, expected);

    let mut calls = 0;
    let cancelled = block_on(model.generate(&case.prompt, &options(case), &mut |p| {
        calls += 1;
        !matches!(p, ImageProgress::Denoising { step: 1, .. })
    }));
    assert!(matches!(cancelled, Err(ModelError::Cancelled)));
    assert_eq!(calls, 3);

    // Sizes the UNet cannot halve are refused before any work.
    let bad = ImageOptions {
        width: case.width + 2,
        ..options(case)
    };
    assert!(matches!(
        block_on(model.generate(&case.prompt, &bad, &mut |_| true)),
        Err(ModelError::State(_))
    ));
    assert_eq!(model.size_multiple(), 4);
}

#[derive(Deserialize)]
struct Sana {
    repo: String,
    prompt: String,
    seed: u64,
    steps: usize,
    guidance: f32,
    width: usize,
    height: usize,
    input_ids: Vec<u32>,
    rows: Vec<usize>,
    text_embeddings: Values,
    step: SanaStep,
    decode: SanaDecode,
    image_128: String,
}

#[derive(Deserialize)]
struct Values {
    values: String,
}

#[derive(Deserialize)]
struct SanaStep {
    time: f32,
    guidance: f32,
    input: String,
    output: Values,
}

#[derive(Deserialize)]
struct SanaDecode {
    seed: u64,
    latent_size: usize,
    image_64: String,
}

fn f32_values(text: &str) -> Vec<f32> {
    base64_decode(text)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// Opens one component of a local pipeline: its single file, else the
/// shards of its index.
fn open_component(dir: &std::path::Path, component: &str) -> Checkpoint<LocalDirSource> {
    let stem = if component == "text_encoder" {
        "model"
    } else {
        "diffusion_pytorch_model"
    };
    let single = format!("{component}/{stem}.safetensors");
    let files = if dir.join(&single).exists() {
        vec![single]
    } else {
        let index: Value = serde_json::from_slice(
            &std::fs::read(dir.join(format!("{component}/{stem}.safetensors.index.json"))).unwrap(),
        )
        .unwrap();
        let mut files: Vec<String> = index["weight_map"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| format!("{component}/{}", v.as_str().unwrap()))
            .collect();
        files.sort();
        files.dedup();
        files
    };
    block_on(Checkpoint::open_files(LocalDirSource::new(dir), files)).unwrap()
}

fn read_config(dir: &std::path::Path, component: &str) -> Value {
    serde_json::from_slice(&std::fs::read(dir.join(component).join("config.json")).unwrap())
        .unwrap()
}

/// Sana-Sprint against diffusers (`diffusion_sana.json`, f32), each
/// component alone so that one at a time is in memory: Gemma 2's rows in
/// `text_format`, one transformer call and a DC-AE decode in `format`,
/// then the whole 512x512 two-step image by PSNR (Gemma in `text_format`
/// too). Errors are relative to the largest reference value.
fn check_sana<B: Backend + Clone>(
    backend: &B,
    format: WeightFormat,
    text_format: WeightFormat,
    label: &str,
    limits: [f32; 3],
    min_psnr: f64,
) {
    let Ok(bytes) = std::fs::read(root().join("fixtures/golden/diffusion_sana.json")) else {
        eprintln!("SKIPPED: no fixtures/golden/diffusion_sana.json");
        return;
    };
    let golden: Sana = serde_json::from_slice(&bytes).unwrap();
    let dir = root()
        .join("fixtures/cache")
        .join(golden.repo.replace('/', "__"));
    let complete = [
        "text_encoder/model-00001-of-00002.safetensors",
        "text_encoder/model-00002-of-00002.safetensors",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    .iter()
    .all(|f| dir.join(f).exists());
    if !complete {
        eprintln!("SKIPPED: {} is not in fixtures/cache", golden.repo);
        return;
    }
    let b = backend;
    let clock = std::time::Instant::now;

    // 1. Gemma 2: the selected rows.
    let tokenizer =
        Tokenizer::from_bytes(&std::fs::read(dir.join("tokenizer/tokenizer.json")).unwrap())
            .unwrap();
    let prompt = sana_prompt(&tokenizer, &golden.prompt).unwrap();
    assert_eq!(prompt.ids, golden.input_ids);
    assert_eq!(prompt.rows, golden.rows);
    let reference_text = f32_values(&golden.text_embeddings.values);
    {
        let checkpoint = open_component(&dir, "text_encoder");
        let loader = Loader::new(&checkpoint, b, text_format);
        let start = clock();
        let gemma = block_on(GemmaTextEncoder::load(
            &loader,
            &read_config(&dir, "text_encoder"),
        ))
        .unwrap();
        let loaded = start.elapsed().as_secs_f64();
        let start = clock();
        let hidden = gemma.forward(b, &prompt.ids).unwrap();
        let all = block_on(b.read(&hidden)).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        let width = gemma.hidden();
        let text: Vec<f32> = prompt
            .rows
            .iter()
            .flat_map(|&r| all[r * width..(r + 1) * width].iter().copied())
            .collect();
        let err = relative_error(&text, &reference_text);
        eprintln!(
            "{label}: Gemma 2 ({text_format}, loaded in {loaded:.1} s) over {} tokens in {elapsed:.2} s, rows error {err:.2e}",
            prompt.ids.len()
        );
        assert!(err < limits[0], "{label}: text error {err:.2e}");
    }

    // 2. One transformer call on the first step's input.
    {
        let checkpoint = open_component(&dir, "transformer");
        let loader = Loader::new(&checkpoint, b, format);
        let transformer = block_on(SanaTransformer::load(
            &loader,
            &read_config(&dir, "transformer"),
        ))
        .unwrap();
        let channels = transformer.in_channels();
        let side = golden.width / 32;
        let text = b
            .tensor(
                &reference_text,
                [golden.rows.len(), transformer.caption_channels()],
            )
            .unwrap();
        let context = transformer.context(b, &text).unwrap();
        let input = Image {
            data: b
                .tensor(&f32_values(&golden.step.input), [side * side, channels])
                .unwrap(),
            height: side,
            width: side,
        };
        let start = clock();
        let out = block_on(transformer.forward(
            b,
            &input,
            golden.step.time,
            golden.step.guidance,
            &context,
        ))
        .unwrap();
        let out = block_on(b.read(&out)).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        let err = relative_error(&out, &f32_values(&golden.step.output.values));
        eprintln!(
            "{label}: transformer ({format}) step at {side}x{side} latents in {elapsed:.2} s, error {err:.2e}"
        );
        assert!(err < limits[1], "{label}: transformer error {err:.2e}");
    }

    // 3. DC-AE: a fixed latent, the image averaged over 4x4 blocks.
    {
        let checkpoint = open_component(&dir, "vae");
        let loader = Loader::new(&checkpoint, b, format);
        let decoder = block_on(DcDecoder::load(&loader, &read_config(&dir, "vae"))).unwrap();
        let side = golden.decode.latent_size;
        let channels = decoder.latent_channels;
        let noise = gaussian_noise(golden.decode.seed, channels * side * side);
        let z = to_channels_last(&noise, channels, side * side);
        let latents = Image {
            data: b.tensor(&z, [side * side, channels]).unwrap(),
            height: side,
            width: side,
        };
        let start = clock();
        let image = decoder.forward(b, &latents).unwrap();
        let pixels = block_on(b.read(&image.data)).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        let (w, small) = (image.width, image.width / 4);
        let mut pooled = vec![0f32; small * small * 3];
        for (i, v) in pixels.iter().enumerate() {
            let (p, c) = (i / 3, i % 3);
            let (y, x) = (p / w, p % w);
            pooled[((y / 4) * small + x / 4) * 3 + c] += v / 16.0;
        }
        let err = relative_error(&pooled, &f32_values(&golden.decode.image_64));
        eprintln!(
            "{label}: DC-AE ({format}) decode of {side}x{side} latents in {elapsed:.2} s, error {err:.2e}"
        );
        assert!(err < limits[2], "{label}: DC-AE error {err:.2e}");
    }

    // 4. The whole pipeline.
    let source = LocalDirSource::new(&dir);
    let start = clock();
    let model = block_on(DiffusionModel::load(
        &source,
        None::<&LocalDirSource>,
        backend.clone(),
        &DiffusionLoadOptions {
            weight_format: format,
            text_encoder_format: Some(text_format),
        },
    ))
    .unwrap();
    let loaded = start.elapsed().as_secs_f64();
    let options = ImageOptions {
        width: golden.width,
        height: golden.height,
        steps: golden.steps,
        guidance: golden.guidance,
        seed: golden.seed,
        negative_prompt: String::new(),
    };
    let start = clock();
    let image = block_on(model.generate(&golden.prompt, &options, &mut |_| true)).unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let ours = downsample(&image.rgba, image.width, image.height, 4);
    let db = psnr(&ours, &base64_decode(&golden.image_128));
    eprintln!(
        "{label}: {}x{} in {} steps in {elapsed:.2} s (loaded in {loaded:.1} s), PSNR {db:.2} dB against diffusers (128x128)",
        golden.width, golden.height, golden.steps
    );
    assert!(db >= min_psnr, "{label}: PSNR {db:.2} dB < {min_psnr}");
}

#[test]
fn sana_matches_diffusers() {
    // The CPU run takes minutes: opt in.
    if std::env::var_os("WEBSLM_SANA_CPU").is_none() {
        eprintln!("SKIPPED: set WEBSLM_SANA_CPU=1 to check Sana-Sprint on the CPU");
        return;
    }
    check_sana(
        &CpuBackend,
        WeightFormat::F16,
        WeightFormat::Q8_0,
        "sana cpu",
        [2e-2, 1e-3, 2e-3],
        30.0,
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn sana_matches_diffusers_gpu() {
    match block_on(GpuBackend::new()) {
        Ok(gpu) => check_sana(
            &gpu,
            WeightFormat::F16,
            WeightFormat::Q8_0,
            "sana webgpu",
            [2e-2, 1e-3, 2e-3],
            30.0,
        ),
        Err(e) => eprintln!("SKIPPED: no GPU ({e})"),
    }
}

#[derive(Deserialize)]
struct Sdxs {
    repo: String,
    prompt: String,
    seed: u64,
    steps: usize,
    guidance: f32,
    width: usize,
    height: usize,
    input_ids: Vec<u32>,
    latents: LatentStats,
    context: LatentStats,
    image_128: String,
}

#[derive(Deserialize)]
struct LatentStats {
    mean: f64,
    std: f64,
    first: Vec<f32>,
}

fn base64_decode(text: &str) -> Vec<u8> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    for c in text.bytes().filter(|&c| c != b'=') {
        let v = ALPHABET.iter().position(|&a| a == c).unwrap() as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

/// Area downsampling of RGBA pixels into RGB, means rounded (as the
/// fixture script does).
fn downsample(rgba: &[u8], width: usize, height: usize, factor: usize) -> Vec<u8> {
    let (w, h) = (width / factor, height / factor);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut sum = 0u32;
                for dy in 0..factor {
                    for dx in 0..factor {
                        let i = ((y * factor + dy) * width + x * factor + dx) * 4 + c;
                        sum += u32::from(rgba[i]);
                    }
                }
                let mean = f64::from(sum) / (factor * factor) as f64;
                out.push(mean.round_ties_even() as u8);
            }
        }
    }
    out
}

/// Peak signal-to-noise ratio of two 8-bit images, in dB.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    10.0 * (255.0 * 255.0 / mse.max(1e-12)).log10()
}

/// Generates the SDXS golden image and checks the final latents (relative
/// error of the first 16 values below `max_latent_error`) and the image
/// (PSNR of the 128x128 area downsample at least `min_psnr` dB).
fn check_sdxs<B: Backend>(
    backend: B,
    format: WeightFormat,
    label: &str,
    max_latent_error: f32,
    min_psnr: f64,
) {
    let Ok(bytes) = std::fs::read(root().join("fixtures/golden/diffusion_sdxs.json")) else {
        eprintln!("SKIPPED: no fixtures/golden/diffusion_sdxs.json");
        return;
    };
    let golden: Sdxs = serde_json::from_slice(&bytes).unwrap();
    let dir = root()
        .join("fixtures/cache")
        .join(golden.repo.replace('/', "__"));
    if !dir
        .join("unet/diffusion_pytorch_model.safetensors")
        .exists()
    {
        eprintln!("SKIPPED: {} is not in fixtures/cache", golden.repo);
        return;
    }
    let source = LocalDirSource::new(&dir);
    let model = block_on(DiffusionModel::load(
        &source,
        None::<&LocalDirSource>,
        backend,
        &DiffusionLoadOptions::with_format(format),
    ))
    .unwrap();
    assert_eq!(model.input_ids(&golden.prompt).unwrap(), golden.input_ids);
    let context = block_on(model.text_embeddings(&golden.prompt)).unwrap();
    let hidden = context.len() / 77;
    let err = relative_error(&context[hidden..hidden + 8], &golden.context.first);
    let n = context.len() as f64;
    let mean = context.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    eprintln!(
        "{label}: text embeddings mean {mean:.5} (ref {:.5}), token 1 error {err:.2e}",
        golden.context.mean
    );
    let options = ImageOptions {
        width: golden.width,
        height: golden.height,
        steps: golden.steps,
        guidance: golden.guidance,
        seed: golden.seed,
        negative_prompt: String::new(),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let start = std::time::Instant::now();
    let latents = block_on(model.denoise(&golden.prompt, &options, &mut |_| true)).unwrap();
    let rgba = block_on(model.decode(&latents, golden.width, golden.height)).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!(
        "{label}: generated in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    let n = latents.len() as f64;
    let mean = latents.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let std = (latents
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0))
        .sqrt();
    let err = relative_error(&latents[..16], &golden.latents.first);
    eprintln!(
        "{label}: latents mean {mean:.5} (ref {:.5}), std {std:.5} (ref {:.5}), first 16 error {err:.2e}",
        golden.latents.mean, golden.latents.std
    );
    assert!(
        err < max_latent_error,
        "{label}: latents error {err:.2e} >= {max_latent_error:.0e}"
    );
    let image = webslm_models::GeneratedImage {
        width: golden.width,
        height: golden.height,
        rgba,
        seed: golden.seed,
    };
    let ours = downsample(&image.rgba, image.width, image.height, 4);
    let reference = base64_decode(&golden.image_128);
    let db = psnr(&ours, &reference);
    eprintln!("{label}: PSNR {db:.2} dB against diffusers (128x128)");
    assert!(db >= min_psnr, "{label}: PSNR {db:.2} dB < {min_psnr}");
}

#[test]
fn sdxs_matches_diffusers() {
    check_sdxs(CpuBackend, WeightFormat::F32, "sdxs cpu f32", 1e-4, 60.0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn sdxs_matches_diffusers_gpu() {
    match block_on(GpuBackend::new()) {
        Ok(gpu) => check_sdxs(gpu, WeightFormat::F16, "sdxs webgpu f16", 1e-2, 45.0),
        Err(e) => eprintln!("SKIPPED: no GPU ({e})"),
    }
}

/// Tensor names and shapes of a test checkpoint.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct Tensors(Vec<(String, Vec<usize>)>);

#[cfg(not(target_arch = "wasm32"))]
impl Tensors {
    fn add(&mut self, name: String, shape: Vec<usize>) {
        self.0.push((name, shape));
    }

    fn conv(&mut self, name: &str, out: usize, inputs: usize, kernel: usize) {
        self.add(format!("{name}.weight"), vec![out, inputs, kernel, kernel]);
        self.add(format!("{name}.bias"), vec![out]);
    }

    fn norm(&mut self, name: &str, channels: usize) {
        self.add(format!("{name}.weight"), vec![channels]);
        self.add(format!("{name}.bias"), vec![channels]);
    }

    fn resnet(&mut self, name: &str, inputs: usize, out: usize) {
        self.norm(&format!("{name}.norm1"), inputs);
        self.conv(&format!("{name}.conv1"), out, inputs, 3);
        self.norm(&format!("{name}.norm2"), out);
        self.conv(&format!("{name}.conv2"), out, out, 3);
        if inputs != out {
            self.conv(&format!("{name}.conv_shortcut"), out, inputs, 1);
        }
    }
}

/// The tensors of Stable Diffusion's full VAE decoder (`AutoencoderKL`,
/// block widths 128, 256, 512, 512, two layers per block): its middle
/// attention is a single head of 512 channels.
#[cfg(not(target_arch = "wasm32"))]
fn sd_vae_decoder_tensors() -> Vec<(String, Vec<usize>)> {
    let mut t = Tensors::default();
    t.conv("post_quant_conv", 4, 4, 1);
    t.conv("decoder.conv_in", 512, 4, 3);
    for i in 0..2 {
        t.resnet(&format!("decoder.mid_block.resnets.{i}"), 512, 512);
    }
    let attn = "decoder.mid_block.attentions.0";
    t.norm(&format!("{attn}.group_norm"), 512);
    for p in ["to_q", "to_k", "to_v", "to_out.0"] {
        t.add(format!("{attn}.{p}.weight"), vec![512, 512]);
        t.add(format!("{attn}.{p}.bias"), vec![512]);
    }
    let widths = [512, 512, 256, 128];
    let mut prev = 512;
    for (i, &out) in widths.iter().enumerate() {
        for r in 0..3 {
            let inputs = if r == 0 { prev } else { out };
            t.resnet(&format!("decoder.up_blocks.{i}.resnets.{r}"), inputs, out);
        }
        if i + 1 < widths.len() {
            t.conv(
                &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                out,
                out,
                3,
            );
        }
        prev = out;
    }
    t.norm("decoder.conv_norm_out", 128);
    t.conv("decoder.conv_out", 3, 128, 3);
    t.0
}

/// The full VAE decoder (a 512-channel single-head attention, wider than
/// the GPU's prefill attention kernel holds) decodes the same image on
/// WebGPU as on the CPU, in f32. Measured on Metal: about 1e-6 of the
/// largest value.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn full_vae_decoder_matches_on_gpu() {
    use webslm_core::checkpoint::Checkpoint;
    use webslm_models::blocks::Loader;
    use webslm_models::diffusion::autoencoder::Decoder;

    let gpu = match block_on(GpuBackend::new()) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("SKIPPED: no GPU ({e})");
            return;
        }
    };
    let mut files = FilesSource::new();
    files.insert(
        "diffusion_pytorch_model.safetensors".to_owned(),
        safetensors(&sd_vae_decoder_tensors()),
    );
    let config = serde_json::json!({
        "_class_name": "AutoencoderKL",
        "block_out_channels": [128, 256, 512, 512],
        "latent_channels": 4,
        "norm_num_groups": 32,
        "scaling_factor": 0.18215,
    });
    let (lh, lw) = (4, 6);
    let latents: Vec<f32> = gaussian_noise(3, lh * lw * 4);
    let checkpoint = block_on(Checkpoint::open_files(
        &files,
        vec!["diffusion_pytorch_model.safetensors".to_owned()],
    ))
    .unwrap();
    let cpu_loader = Loader::new(&checkpoint, &CpuBackend, WeightFormat::F32);
    let cpu_decoder = block_on(Decoder::load(&cpu_loader, &config)).unwrap();
    let expected = block_on(cpu_decoder.decode(&CpuBackend, &latents, lh, lw)).unwrap();
    drop(cpu_decoder);
    let gpu_loader = Loader::new(&checkpoint, &gpu, WeightFormat::F32);
    let gpu_decoder = block_on(Decoder::load(&gpu_loader, &config)).unwrap();
    let actual = block_on(gpu_decoder.decode(&gpu, &latents, lh, lw)).unwrap();
    assert_eq!(actual.len(), lh * 8 * lw * 8 * 3);
    let err = relative_error(&actual, &expected);
    eprintln!("full VAE decoder, webgpu vs cpu: error {err:.2e}");
    assert!(err < 1e-4, "webgpu vs cpu: {err:.2e}");
}

/// Loads the pipeline in `files` and generates one image.
fn load_and_generate(files: &FilesSource, case: &Case) -> Result<usize, ModelError> {
    let model = block_on(DiffusionModel::load(
        files,
        None::<&FilesSource>,
        CpuBackend,
        &DiffusionLoadOptions::with_format(WeightFormat::F32),
    ))?;
    let image = block_on(model.generate(&case.prompt, &options(case), &mut |_| true))?;
    // Never pixels that do not match the announced size.
    assert_eq!(image.rgba.len(), image.width * image.height * 4);
    Ok(image.rgba.len())
}

/// Every setting of every component replaced by zeros, huge values,
/// fractions and other types gives an error or an image, never a panic,
/// which would stop the whole WebAssembly instance.
#[test]
fn hostile_configs_do_not_panic() {
    fn paths(value: &Value, prefix: &[String], out: &mut Vec<Vec<String>>) {
        for (key, value) in value.as_object().into_iter().flatten() {
            let mut path = prefix.to_vec();
            path.push(key.clone());
            paths(value, &path, out);
            out.push(path);
        }
    }
    let long = Value::Array(vec![Value::from(8); 70]);
    let values: Vec<Value> = [0, 1, 3, 1 << 31, 1 << 32, 1 << 40, 1 << 62, u64::MAX]
        .map(Value::from)
        .into_iter()
        .chain([-1.0, 0.5, 1.5, 1e300].map(Value::from))
        .chain(["x".into(), Value::Null, serde_json::json!([]), long])
        .collect();
    let mut failures = Vec::new();
    for golden in [tiny(), golden_file("diffusion_sana_tiny.json")] {
        for case in &golden.cases {
            let files = source(&golden.shared_files, case);
            assert!(load_and_generate(&files, case).is_ok(), "{}", case.name);
            for (file, config) in case.files.iter().filter(|(_, v)| v.is_object()) {
                let mut keys = Vec::new();
                paths(config, &[], &mut keys);
                for path in keys.iter().filter(|p| !p[0].starts_with('_')) {
                    for value in &values {
                        let what = format!("{}: {file}: {} = {value}", case.name, path.join("."));
                        // Shown (with `--nocapture`) before a failed
                        // allocation aborts.
                        println!("{what}");
                        let mut changed = config.clone();
                        let mut at = &mut changed;
                        for key in path {
                            at = &mut at[key.as_str()];
                        }
                        *at = value.clone();
                        let mut files = files.clone();
                        files.insert(file.clone(), changed.to_string());
                        let run = std::panic::AssertUnwindSafe(|| {
                            let _ = load_and_generate(&files, case);
                        });
                        if std::panic::catch_unwind(run).is_err() {
                            failures.push(what);
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "panicked on:\n{}", failures.join("\n"));
}

/// A decoder that upsamples by another factor than its config's levels say
/// is refused: the image would not have the size asked for.
#[test]
fn a_decoder_of_another_scale_is_refused() {
    let golden = tiny();
    let case = &golden.cases[0];
    let mut files = source(&golden.shared_files, case);
    let mut config = case.files["vae/config.json"].clone();
    config["upsampling_scaling_factor"] = Value::from(3);
    files.insert("vae/config.json", config.to_string());
    let error = load_and_generate(&files, case).unwrap_err().to_string();
    assert!(error.contains("upsamples by"), "{error}");
}
