//! Vision-language models against `transformers` goldens
//! (`scripts/fixtures/make_vision_fixtures.py`, on `fixtures/images/`):
//! the processor's prompt and token ids, the image (or video) embeddings,
//! the logits from the first image token on and the greedy answer, on the
//! CPU and (natively, when an adapter is available) on the GPU.
//!
//! Checkpoints are read from `fixtures/cache/` (`uv run
//! scripts/fixtures/make_vision_fixtures.py --download-only`); a missing
//! one skips its test.

#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};
use std::rc::Rc;

use pollster::block_on;
use serde::Deserialize;
use serde_json::Map;
use webslm_core::{ChatMessage, ContentPart, Image, LocalDirSource, Media, Video, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{
    ForwardOptions, GenerateOptions, LanguageModel, LoadOptions, Logits, MediaOptions, Session,
};
use webslm_ops::Backend;

#[derive(Deserialize)]
struct Summary {
    mean: f64,
    std: f64,
    head: Vec<f32>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    /// `"image"` (the default) or `"video"`.
    #[serde(default)]
    media: Option<String>,
    /// `"torchvision"` when the reference resized the pixels with
    /// torchvision (video processors have no Pillow backend), `"pillow"`
    /// otherwise.
    #[serde(default)]
    resize: Option<String>,
    processor: Map<String, serde_json::Value>,
    messages: Vec<ChatMessage>,
    input_ids: Vec<u32>,
    image_runs: Vec<(usize, usize)>,
    image_features: Vec<Summary>,
    top_logits: Vec<(u32, f32)>,
    first_position: usize,
    position_argmax: Vec<u32>,
    greedy_ids: Vec<u32>,
    greedy_margins: Vec<f32>,
}

#[derive(Deserialize)]
struct Golden {
    repo: String,
    image: String,
    #[serde(default)]
    clip: Option<String>,
    #[serde(default)]
    clip_frames: usize,
    #[serde(default)]
    clip_fps: f64,
    cases: Vec<Case>,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden(key: &str) -> Golden {
    let path = root().join(format!("fixtures/golden/vision_{key}.json"));
    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
}

/// The checkpoint directory, when downloaded.
fn checkpoint(repo: &str) -> Option<PathBuf> {
    let dir = root().join("fixtures/cache").join(repo.replace('/', "__"));
    dir.join("config.json").exists().then_some(dir)
}

fn load_png(path: &Path) -> Image {
    let decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    let channels = match info.color_type {
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Grayscale => 1,
        other => panic!("unexpected PNG color type {other:?}"),
    };
    Image::from_pixels(
        info.width,
        info.height,
        channels,
        &buf[..info.buffer_size()],
    )
    .unwrap()
}

/// The processor settings of a case, as overrides of the checkpoint's.
fn media_options(case: &Case) -> MediaOptions {
    MediaOptions {
        overrides: case.processor.clone(),
        ..MediaOptions::default()
    }
}

/// The test clip: frames side by side in one image.
fn load_clip(golden: &Golden) -> Video {
    let strip = load_png(&root().join(golden.clip.as_ref().expect("the golden has no clip")));
    let w = strip.width() / golden.clip_frames as u32;
    let frames = (0..golden.clip_frames as u32)
        .map(|i| strip.crop(i * w, 0, w, strip.height()).unwrap())
        .collect();
    Video::from_frames(frames, golden.clip_fps).unwrap()
}

fn summarize(values: &[f32]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean, var.sqrt())
}

/// Tolerances of one backend: image embeddings (relative to their standard
/// deviation) and logits (absolute).
#[derive(Clone, Copy)]
struct Tolerance {
    features: f64,
    logits: f32,
}

fn check<B: Backend>(lm: LanguageModel<B>, key: &str, golden: &Golden, tolerance: &Tolerance) {
    let image = load_png(&root().join(&golden.image));
    let lm = Rc::new(lm);
    for case in &golden.cases {
        let what = format!("{key}/{}", case.name);
        // The video processors resize with torchvision, whose Lanczos and
        // bicubic filters differ from Pillow's (which webslm follows) by a
        // few levels on edges: the encoders amplify that into small
        // differences of the embeddings and logits. (Its antialiased
        // bilinear filter, LFM2-VL's, matches Pillow's.)
        let loose = matches!(
            (case.resize.as_deref(), case.media.as_deref()),
            (Some("torchvision"), Some("video"))
        );
        let tol = &match (case.resize.as_deref(), case.media.as_deref()) {
            (Some("torchvision"), Some("video")) => Tolerance {
                features: tolerance.features.max(0.1),
                logits: tolerance.logits.max(0.25),
            },
            _ => *tolerance,
        };
        let options = media_options(case);
        let media = match case.media.as_deref() {
            Some("video") => [Media::Video(load_clip(golden))],
            _ => [Media::Image(image.clone())],
        };
        let prompt = lm
            .media_prompt(&case.messages, &media, &Map::new(), &options)
            .unwrap();
        assert_eq!(prompt.ids, case.input_ids, "{what}: token ids");
        assert_eq!(prompt.runs(), case.image_runs, "{what}: image runs");

        // Image embeddings, run by run.
        let vision = lm.vision.as_ref().unwrap();
        let b = lm.model.backend();
        let runs = vision.encode(b, &prompt.media()[0]).unwrap();
        assert_eq!(runs.len(), case.image_features.len(), "{what}: runs");
        let mut worst_feature = 0f64;
        for (i, (run, expected)) in runs.iter().zip(&case.image_features).enumerate() {
            let values = block_on(b.read(run)).unwrap();
            let (mean, std) = summarize(&values);
            let scale = expected.std.max(1e-3);
            assert!(
                (mean - expected.mean).abs() <= tol.features * scale
                    && (std - expected.std).abs() <= tol.features * scale,
                "{what}: run {i} embeddings mean {mean} std {std}, expected {} {}",
                expected.mean,
                expected.std
            );
            for (j, (&got, &want)) in values.iter().zip(&expected.head).enumerate() {
                worst_feature = worst_feature.max(f64::from((got - want).abs()) / scale);
                assert!(
                    f64::from((got - want).abs()) <= tol.features * scale,
                    "{what}: run {i} embedding {j} is {got}, expected {want}"
                );
            }
        }

        // Logits of every position from the first image token on.
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let all = ForwardOptions {
            logits: Logits::All,
            hidden_states: Vec::new(),
        };
        let (start, out) = block_on(session.score_media(&prompt, &all)).unwrap();
        assert_eq!(start, 0);
        let logits = out.logits.unwrap();
        let vocab = lm.model.vocab_size();
        let rows: Vec<&[f32]> = logits.chunks_exact(vocab).collect();
        let last = rows[rows.len() - 1];
        let mut worst_logit = 0f32;
        for &(id, value) in &case.top_logits {
            let got = last[id as usize];
            worst_logit = worst_logit.max((got - value).abs());
            assert!(
                (got - value).abs() <= tol.logits,
                "{what}: last logit of {id} is {got}, expected {value}"
            );
        }
        let mut mismatched = 0;
        for (offset, &expected) in case.position_argmax.iter().enumerate() {
            let row = rows[case.first_position + offset];
            let best = argmax(row);
            if best != expected {
                // Allowed only on near ties.
                let gap = row[best as usize] - row[expected as usize];
                assert!(
                    gap <= tol.logits,
                    "{what}: position {} predicts {best}, expected {expected} (gap {gap})",
                    case.first_position + offset
                );
                mismatched += 1;
            }
        }
        // Near ties among the positions (most of them image tokens, whose
        // predictions mean little): a few with exact pixels, one in twenty
        // with torchvision's.
        let allowed = if loose {
            case.position_argmax.len() / 20
        } else {
            2
        };
        assert!(
            mismatched <= allowed,
            "{what}: {mismatched} argmax differences"
        );

        // Greedy answer, stop tokens ignored, until the first near tie.
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let generate = GenerateOptions {
            max_new_tokens: case.greedy_ids.len(),
            ignore_stop_tokens: true,
            ..GenerateOptions::default()
        };
        let mut generation = session
            .chat_with_media(&case.messages, &media, &options, generate)
            .unwrap();
        let mut tokens = Vec::new();
        while let Some(step) = block_on(generation.next()).unwrap() {
            tokens.push(step.token);
        }
        let mut matched = 0;
        for (i, (&got, &want)) in tokens.iter().zip(&case.greedy_ids).enumerate() {
            if case.greedy_margins[i] < 2.0 * tol.logits {
                break;
            }
            assert_eq!(got, want, "{what}: greedy token {i} ({tokens:?})");
            matched += 1;
        }
        eprintln!(
            "{what}: {} tokens, {} image runs; embeddings within {worst_feature:.2e} std, last logits within {worst_logit:.2e}, {mismatched} argmax near-ties, greedy {matched}/{} tokens checked",
            prompt.ids.len(),
            runs.len(),
            case.greedy_ids.len()
        );
    }
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

fn options() -> LoadOptions {
    LoadOptions {
        weight_format: WeightFormat::F32,
        ..LoadOptions::default()
    }
}

const CPU: Tolerance = Tolerance {
    features: 2e-3,
    logits: 0.02,
};

const GPU: Tolerance = Tolerance {
    features: 5e-3,
    logits: 0.05,
};

/// Checks the golden `key` on the CPU, when its checkpoint is downloaded.
fn on_cpu(key: &str, tol: &Tolerance) {
    let golden = golden(key);
    let Some(dir) = checkpoint(&golden.repo) else {
        eprintln!("skipped: {} is not in fixtures/cache", golden.repo);
        return;
    };
    let lm = block_on(LanguageModel::load(
        LocalDirSource::new(dir),
        CpuBackend::default(),
        &options(),
    ))
    .unwrap();
    assert!(lm.is_vision_language());
    check(lm, key, &golden, tol);
}

/// Checks the golden `key` on the GPU, when its checkpoint is downloaded
/// and an adapter is available.
fn on_gpu(key: &str, tol: &Tolerance) {
    let golden = golden(key);
    let Some(dir) = checkpoint(&golden.repo) else {
        eprintln!("skipped: {} is not in fixtures/cache", golden.repo);
        return;
    };
    let Ok(gpu) = block_on(webslm_gpu::GpuBackend::new()) else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let lm = block_on(LanguageModel::load(
        LocalDirSource::new(dir),
        gpu,
        &options(),
    ))
    .unwrap();
    check(lm, key, &golden, tol);
}

#[test]
fn smolvlm_matches_transformers_on_cpu() {
    on_cpu("smolvlm", &CPU);
}

#[test]
fn smolvlm_matches_transformers_on_gpu() {
    on_gpu("smolvlm", &GPU);
}

#[test]
fn lfm2_vl_matches_transformers_on_cpu() {
    on_cpu("lfm2_vl", &CPU);
}

#[test]
fn lfm2_vl_matches_transformers_on_gpu() {
    on_gpu("lfm2_vl", &GPU);
}

#[test]
fn smolvlm2_video_matches_transformers_on_cpu() {
    on_cpu("smolvlm2_video", &CPU);
}

#[test]
fn smolvlm2_video_matches_transformers_on_gpu() {
    on_gpu("smolvlm2_video", &GPU);
}

#[test]
fn qwen35_vision_matches_transformers_on_cpu() {
    on_cpu("qwen35", &CPU);
}

#[test]
fn qwen35_vision_matches_transformers_on_gpu() {
    on_gpu("qwen35", &GPU);
}

#[test]
fn images_in_the_cache_are_reused_and_told_apart() {
    let golden = golden("smolvlm");
    let Some(dir) = checkpoint(&golden.repo) else {
        eprintln!("skipped: {} is not in fixtures/cache", golden.repo);
        return;
    };
    let lm = Rc::new(
        block_on(LanguageModel::load(
            LocalDirSource::new(dir),
            CpuBackend::default(),
            &options(),
        ))
        .unwrap(),
    );
    let image = load_png(&root().join(&golden.image));
    let options = MediaOptions {
        longest_edge: Some(512),
        ..MediaOptions::default()
    };
    let ask = |text: &str| {
        ChatMessage::with_parts(
            "user",
            vec![ContentPart::Image, ContentPart::Text(text.to_owned())],
        )
    };
    let generate = GenerateOptions {
        max_new_tokens: 4,
        ..GenerateOptions::default()
    };
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let first = vec![ask("What shapes are there?")];
    let out = block_on(async {
        let mut g = session
            .chat_with_media(
                &first,
                &[Media::Image(image.clone())],
                &options,
                generate.clone(),
            )
            .unwrap();
        while g.next().await.unwrap().is_some() {}
        g.stats()
    });
    assert_eq!(out.reused_tokens, 0);
    // Same image, next turn: the image tokens come from the cache.
    let mut second = first.clone();
    second.push(ChatMessage::assistant("Shapes."));
    second.push(ChatMessage::user("And colors?"));
    let stats = block_on(async {
        let mut g = session
            .chat_with_media(
                &second,
                &[Media::Image(image.clone())],
                &options,
                generate.clone(),
            )
            .unwrap();
        while g.next().await.unwrap().is_some() {}
        g.stats()
    });
    assert!(stats.reused_tokens > 64, "{stats:?}");
    // Another image with the same question: recomputed from its tokens.
    let mut flipped = image.rgb().to_vec();
    flipped.reverse();
    let other = Image::from_rgb(image.width(), image.height(), flipped).unwrap();
    let stats = block_on(async {
        let mut g = session
            .chat_with_media(&first, &[Media::Image(other)], &options, generate.clone())
            .unwrap();
        while g.next().await.unwrap().is_some() {}
        g.stats()
    });
    assert!(stats.reused_tokens <= 5, "{stats:?}");
    // A conversation with an image part and no image fails cleanly.
    assert!(session.chat(&first, generate).is_err());
}
