//! Corrupt settings of vision, speech and encoder checkpoints: every number
//! of their JSON files replaced by zeros, huge values, fractions and other
//! types must give an error or a result, never a panic, which would stop
//! the whole WebAssembly instance.

use serde_json::{Value, json};
use webslm_core::vision::{Image, Media, Video};
use webslm_core::{Audio, ProcessorConfig};
use webslm_ops::Backend;

use super::*;
use crate::blocks::Loader;

/// Values put in place of a setting.
pub(super) fn hostile_values() -> Vec<Value> {
    vec![
        json!(0),
        json!(1),
        json!(3),
        json!(-1),
        json!(0.5),
        json!(1.5),
        json!(1u64 << 31),
        json!(1u64 << 32),
        json!(1u64 << 40),
        json!(1u64 << 62),
        json!(u64::MAX),
        json!(1e300),
        json!("x"),
        json!([]),
        json!({}),
        json!(null),
    ]
}

/// The keys of `config`, those of its nested objects, and `extra` ones it
/// does not have.
pub(super) fn paths(config: &Value, extra: &[&str]) -> Vec<Vec<String>> {
    fn walk(value: &Value, prefix: &[String], out: &mut Vec<Vec<String>>) {
        for (key, value) in value.as_object().into_iter().flatten() {
            let mut path = prefix.to_vec();
            path.push(key.clone());
            walk(value, &path, out);
            out.push(path);
        }
    }
    let mut out = Vec::new();
    walk(config, &[], &mut out);
    for &key in extra {
        if config.get(key).is_none() {
            out.push(vec![key.to_owned()]);
        }
    }
    out
}

/// `config` with `value` at `path`.
pub(super) fn with_value(config: &Value, path: &[String], value: Value) -> Value {
    let mut changed = config.clone();
    let mut at = &mut changed;
    for key in path {
        at = &mut at[key.as_str()];
    }
    *at = value;
    changed
}

/// The F32 tensors of the checkpoint in `source`.
fn tensors(source: &FilesSource) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let file = &source.0["model.safetensors"];
    let header = webslm_core::SafetensorsHeader::parse(file).unwrap();
    header
        .tensors
        .iter()
        .map(|(name, t)| {
            let range = header.absolute_range(name).unwrap();
            let bytes = &file[range.start as usize..range.end as usize];
            let values = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (name.clone(), t.shape.clone(), values)
        })
        .collect()
}

/// Gives `run` the checkpoint in `source` with each tensor `keep` names in
/// other shapes, and what changed.
pub(super) fn each_shape(
    source: &FilesSource,
    keep: impl Fn(&str) -> bool,
    mut run: impl FnMut(String, &FilesSource),
) {
    let tensors = tensors(source);
    for (t, (name, shape, _)) in tensors.iter().enumerate() {
        if !keep(name) {
            continue;
        }
        let (rows, cols) = (shape[0], *shape.last().unwrap());
        for new in [
            vec![],
            vec![0],
            vec![1],
            vec![0, cols],
            vec![rows, 0],
            vec![0, 0],
            vec![1, 1],
            vec![1, cols],
            vec![rows, 1],
            vec![cols, rows],
            vec![rows * cols],
            vec![1, rows, cols],
            vec![rows / 2, cols],
        ] {
            let mut changed = tensors.clone();
            let n = new.iter().product();
            let what = format!("{name} {shape:?} as {new:?}");
            changed[t].1 = new;
            changed[t].2.resize(n, 0.5);
            let mut source = source.clone();
            source.insert("model.safetensors", safetensors(&changed));
            run(what, &source);
        }
    }
}

/// Runs `run` on `source` with every setting of `files` (and the `extra`
/// ones of each) replaced in turn, and fails when one of them panics.
fn check_files(
    name: &str,
    source: &FilesSource,
    files: &[(&str, &[&str])],
    run: impl Fn(&FilesSource) -> Result<(), String>,
) {
    assert_eq!(run(source), Ok(()), "{name}");
    let mut failures = Vec::new();
    for (file, extra) in files {
        let config: Value = serde_json::from_slice(&source.0[*file]).unwrap();
        for path in paths(&config, extra) {
            for value in hostile_values() {
                let what = format!("{name}: {file}: {} = {value}", path.join("."));
                // Shown (with `--nocapture`) before a failed allocation
                // aborts.
                println!("{what}");
                let mut source = source.clone();
                source.insert(*file, with_value(&config, &path, value).to_string());
                let run = std::panic::AssertUnwindSafe(|| run(&source));
                if std::panic::catch_unwind(run).is_err() {
                    failures.push(what);
                }
            }
        }
    }
    assert!(failures.is_empty(), "panicked on:\n{}", failures.join("\n"));
}

/// Width of the synthetic encoders, their heads, and the width of what they
/// project to.
const WIDTH: usize = 8;
const ENC_HEADS: usize = 2;
const TEXT: usize = 6;

impl Builder {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
            seed: 0,
        }
    }

    /// `{name}.weight` (`shape`) and `{name}.bias`.
    fn affine(&mut self, name: &str, shape: &[usize]) {
        self.add(&format!("{name}.weight"), shape, 0.3);
        self.add(&format!("{name}.bias"), &shape[..1], 0.1);
    }

    /// The weight and bias of a LayerNorm.
    fn layer_norm(&mut self, name: &str, n: usize) {
        self.norm(&format!("{name}.weight"), n);
        self.add(&format!("{name}.bias"), &[n], 0.1);
    }

    /// Two SigLIP layers and the final norm under `p`.
    fn siglip(&mut self, p: &str) {
        for i in 0..2 {
            let l = format!("{p}.encoder.layers.{i}");
            self.layer_norm(&format!("{l}.layer_norm1"), WIDTH);
            self.layer_norm(&format!("{l}.layer_norm2"), WIDTH);
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                self.affine(&format!("{l}.self_attn.{name}"), &[WIDTH, WIDTH]);
            }
            self.affine(&format!("{l}.mlp.fc1"), &[12, WIDTH]);
            self.affine(&format!("{l}.mlp.fc2"), &[WIDTH, 12]);
        }
        self.layer_norm(&format!("{p}.post_layernorm"), WIDTH);
    }
}

/// The text settings the vision checkpoints nest.
fn text_settings() -> Value {
    json!({"hidden_size": TEXT, "num_hidden_layers": 1, "num_attention_heads": 1,
           "vocab_size": VOCAB})
}

/// SmolVLM2: 2-pixel patches grouped by 2, tiles of 8 pixels.
fn idefics3() -> FilesSource {
    let mut b = Builder::new();
    let p = "model.vision_model";
    b.affine(
        &format!("{p}.embeddings.patch_embedding"),
        &[WIDTH, 3, 2, 2],
    );
    b.add(
        &format!("{p}.embeddings.position_embedding.weight"),
        &[16, WIDTH],
        0.3,
    );
    b.siglip(p);
    b.add(
        "model.connector.modality_projection.proj.weight",
        &[TEXT, 4 * WIDTH],
        0.3,
    );
    vision_source(
        &b,
        json!({"model_type": "smolvlm", "image_token_id": 258, "scale_factor": 2,
               "text_config": text_settings(),
               "vision_config": {"num_attention_heads": ENC_HEADS, "layer_norm_eps": 1e-6,
                   "image_size": 8, "patch_size": 2, "hidden_act": "gelu_pytorch_tanh"}}),
        json!({"do_resize": true, "size": {"longest_edge": 16},
               "max_image_size": {"longest_edge": 8}, "do_image_splitting": true,
               "image_seq_len": 4, "rescale_factor": 0.00392, "resample": 1,
               "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
               "video_sampling": {"video_size": {"longest_edge": 8}, "fps": 1, "max_frames": 2}}),
    )
}

/// LFM2-VL: 2-pixel patches grouped by 2, tiles of 8 pixels.
fn lfm2_vl() -> FilesSource {
    let mut b = Builder::new();
    let p = "model.vision_tower.vision_model";
    b.affine(&format!("{p}.embeddings.patch_embedding"), &[WIDTH, 12]);
    b.add(
        &format!("{p}.embeddings.position_embedding.weight"),
        &[16, WIDTH],
        0.3,
    );
    b.siglip(p);
    let projector = "model.multi_modal_projector";
    b.layer_norm(&format!("{projector}.layer_norm"), 4 * WIDTH);
    b.affine(&format!("{projector}.linear_1"), &[10, 4 * WIDTH]);
    b.affine(&format!("{projector}.linear_2"), &[TEXT, 10]);
    vision_source(
        &b,
        // Like the released checkpoints, repeats the tile size: the default
        // (512) makes 65,536 patches of 2 pixels, minutes of attention.
        json!({"model_type": "lfm2_vl", "image_token_id": 258, "downsample_factor": 2,
               "tile_size": 8,
               "text_config": text_settings(),
               "vision_config": {"num_attention_heads": ENC_HEADS, "layer_norm_eps": 1e-6}}),
        json!({"encoder_patch_size": 2, "tile_size": 8, "min_tiles": 2, "max_tiles": 4,
               "min_image_tokens": 2, "max_image_tokens": 6, "max_pixels_tolerance": 2.0,
               "do_image_splitting": true, "use_thumbnail": true, "rescale_factor": 0.00392,
               "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}),
    )
}

/// Qwen3.5: 2-pixel patches over 2 frames, merged by 2.
fn qwen3_5() -> FilesSource {
    let mut b = Builder::new();
    let p = "model.visual";
    b.affine(&format!("{p}.patch_embed.proj"), &[WIDTH, 3, 2, 2, 2]);
    b.add(&format!("{p}.pos_embed.weight"), &[16, WIDTH], 0.3);
    for i in 0..2 {
        let l = format!("{p}.blocks.{i}");
        b.layer_norm(&format!("{l}.norm1"), WIDTH);
        b.layer_norm(&format!("{l}.norm2"), WIDTH);
        b.affine(&format!("{l}.attn.qkv"), &[3 * WIDTH, WIDTH]);
        b.affine(&format!("{l}.attn.proj"), &[WIDTH, WIDTH]);
        b.affine(&format!("{l}.mlp.linear_fc1"), &[12, WIDTH]);
        b.affine(&format!("{l}.mlp.linear_fc2"), &[WIDTH, 12]);
    }
    b.layer_norm(&format!("{p}.merger.norm"), WIDTH);
    b.affine(&format!("{p}.merger.linear_fc1"), &[4 * WIDTH, 4 * WIDTH]);
    b.affine(&format!("{p}.merger.linear_fc2"), &[TEXT, 4 * WIDTH]);
    vision_source(
        &b,
        json!({"model_type": "qwen3_5", "image_token_id": 258, "video_token_id": 257,
               "text_config": text_settings(),
               "vision_config": {"num_heads": ENC_HEADS, "patch_size": 2,
                   "temporal_patch_size": 2, "spatial_merge_size": 2,
                   "rope_parameters": {"rope_theta": 10000.0}}}),
        // The pixel limits are read again when `size` is not usable: the
        // defaults make 16,384 patches of 2 pixels, minutes of attention.
        json!({"size": {"shortest_edge": 32, "longest_edge": 512}, "patch_size": 2,
               "min_pixels": 32, "max_pixels": 512,
               "temporal_patch_size": 2, "merge_size": 2, "rescale_factor": 0.00392,
               "fps": 2.0, "min_frames": 2, "max_frames": 4,
               "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}),
    )
}

fn vision_source(b: &Builder, config: Value, processor: Value) -> FilesSource {
    let mut source = FilesSource::new();
    source.insert("model.safetensors", safetensors(&b.tensors));
    source.insert("config.json", config.to_string());
    source.insert("preprocessor_config.json", processor.to_string());
    source
}

/// A `width x height` gradient.
fn picture(width: u32, height: u32) -> Image {
    let rgb = (0..width * height * 3).map(|i| (i % 251) as u8).collect();
    Image::from_rgb(width, height, rgb).unwrap()
}

fn load_vision(source: &FilesSource) -> Result<VisionModel<CpuBackend>> {
    let config = ModelConfig::from_slice(&source.0["config.json"])?;
    let processor = ProcessorConfig::from_files(&[&source.0["preprocessor_config.json"]])?;
    let checkpoint = block_on(Checkpoint::open(source))?;
    let loader = Loader::new(&checkpoint, &CpuBackend, WeightFormat::F32);
    let model = block_on(VisionModel::load(&config, &processor, None, &loader))?;
    model.ok_or_else(|| ModelError::State("no vision model".to_owned()))
}

/// Prepares and encodes images of several shapes, and a video.
fn see(model: &VisionModel<CpuBackend>, options: &MediaOptions) -> Result<()> {
    let mut media: Vec<Media> = [(20, 12), (9, 9), (3, 40)]
        .map(|(w, h)| Media::Image(picture(w, h)))
        .to_vec();
    if model.supports_video() {
        let frames = vec![picture(12, 10); 5];
        media.push(Media::Video(Video::from_frames(frames, 2.0)?));
    }
    for item in &media {
        let prepared = model.prepare(item, options)?;
        let encoded = model.encode(&CpuBackend, &prepared)?;
        for (tensor, &tokens) in encoded.iter().zip(prepared.runs()) {
            assert_eq!(CpuBackend.shape(tensor), [tokens, TEXT]);
        }
        assert_eq!(encoded.len(), prepared.runs().len());
    }
    Ok(())
}

#[test]
fn hostile_vision_configs_do_not_panic() {
    let config_keys: &[&str] = &[
        "scale_factor",
        "downsample_factor",
        "encoder_patch_size",
        "tile_size",
        "vision_feature_layer",
    ];
    let processor_keys: &[&str] = &["num_frames", "min_pixels", "max_pixels", "do_rescale"];
    for (name, source) in [
        ("idefics3", idefics3()),
        ("lfm2_vl", lfm2_vl()),
        ("qwen3_5", qwen3_5()),
    ] {
        check_files(
            name,
            &source,
            &[
                ("config.json", config_keys),
                ("preprocessor_config.json", processor_keys),
            ],
            |source| {
                let model = load_vision(source).map_err(|e| e.to_string())?;
                see(&model, &MediaOptions::default()).map_err(|e| e.to_string())
            },
        );
    }
}

/// The same values given as options of one call, which are read after the
/// load.
#[test]
fn hostile_processor_overrides_do_not_panic() {
    for (name, source) in [
        ("idefics3", idefics3()),
        ("lfm2_vl", lfm2_vl()),
        ("qwen3_5", qwen3_5()),
    ] {
        let model = load_vision(&source).unwrap();
        let processor: Value =
            serde_json::from_slice(&source.0["preprocessor_config.json"]).unwrap();
        let mut failures = Vec::new();
        for path in paths(&processor, &["downsample_factor", "min_pixels"]) {
            for value in hostile_values() {
                let what = format!("{name}: {} = {value}", path.join("."));
                println!("{what}");
                let changed = with_value(&processor, &path, value);
                let key = path[0].as_str();
                let options = MediaOptions {
                    overrides: [(key.to_owned(), changed[key].clone())]
                        .into_iter()
                        .collect(),
                    ..MediaOptions::default()
                };
                let run = std::panic::AssertUnwindSafe(|| see(&model, &options));
                if std::panic::catch_unwind(run).is_err() {
                    failures.push(what);
                }
            }
        }
        for edge in [0, 1, usize::MAX] {
            let options = MediaOptions {
                longest_edge: Some(edge),
                max_frames: Some(edge),
                fps: Some(f64::MAX),
                ..MediaOptions::default()
            };
            let _ = see(&model, &options);
        }
        assert!(failures.is_empty(), "panicked on:\n{}", failures.join("\n"));
    }
}

/// Options of one call that replace these processor settings.
fn overrides<const N: usize>(settings: [(&str, Value); N]) -> MediaOptions {
    MediaOptions {
        overrides: settings
            .map(|(key, value)| (key.to_owned(), value))
            .into_iter()
            .collect(),
        ..MediaOptions::default()
    }
}

/// The prompt's image tokens, its runs and the embeddings, each counted.
fn count_tokens(
    model: &VisionModel<CpuBackend>,
    image: Image,
    options: &MediaOptions,
) -> Result<[usize; 3]> {
    let prepared = model.prepare(&Media::Image(image), options)?;
    let encoded = model.encode(&CpuBackend, &prepared)?;
    Ok([
        prepared.prompt().matches("<image>").count(),
        prepared.runs().iter().sum(),
        encoded.iter().map(|t| CpuBackend.shape(t)[0]).sum(),
    ])
}

/// An image cut into a single tile takes the tokens of the tile, not those
/// of the size it would be resized to on its own.
#[test]
fn a_single_lfm2_tile_has_its_own_tokens() {
    let model = load_vision(&lfm2_vl()).unwrap();
    // Square, too large for one image, and below 4 tiles 1x1 is the only
    // square grid. A tile of 10 pixels holds 5 patches a side, whose last row
    // and column do not make a block of 2.
    for (tile, max_tokens, tokens) in [(8, 6, 4), (8, 3, 4), (10, 6, 4), (10, 3, 4), (12, 3, 9)] {
        let options = overrides([
            ("min_tiles", json!(1)),
            ("max_tiles", json!(3)),
            ("tile_size", json!(tile)),
            ("max_image_tokens", json!(max_tokens)),
        ]);
        let counts = count_tokens(&model, picture(40, 40), &options)
            .unwrap_or_else(|e| panic!("tile {tile}, max {max_tokens}: {e}"));
        assert_eq!(counts, [tokens; 3], "tile {tile}, max {max_tokens}");
    }
}

/// The prompt asks for as many image tokens as the encoder makes, whatever
/// the tile size, the grid, the thumbnail and the separators.
#[test]
fn lfm2_prompts_hold_the_tokens_of_the_encoder() {
    let model = load_vision(&lfm2_vl()).unwrap();
    let mut failures = Vec::new();
    for tile in 4..=19 {
        for (min_tiles, max_tiles) in [(1, 1), (1, 3), (2, 4)] {
            for (thumbnail, special) in [(true, true), (false, true), (true, false)] {
                let options = overrides([
                    ("tile_size", json!(tile)),
                    ("min_tiles", json!(min_tiles)),
                    ("max_tiles", json!(max_tiles)),
                    ("use_thumbnail", json!(thumbnail)),
                    ("use_image_special_tokens", json!(special)),
                ]);
                for (w, h) in [(40, 40), (9, 9), (50, 11), (7, 61), (23, 30)] {
                    let counts = count_tokens(&model, picture(w, h), &options);
                    if !matches!(&counts, Ok([a, b, c]) if a == b && b == c && *a > 0) {
                        failures.push(format!(
                            "{w}x{h}, tile {tile}, {min_tiles} to {max_tiles} tiles, \
                             thumbnail {thumbnail}, separators {special}: {counts:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Settings that are each in range but multiply to gigabytes are refused
/// before anything is allocated.
#[test]
fn oversized_vision_settings_are_refused() {
    let refused = |source: &FilesSource, options: &MediaOptions| {
        let model = load_vision(source).unwrap();
        let prepared = model.prepare(&Media::Image(picture(40, 40)), options);
        let Err(error) = prepared else {
            panic!("prepared");
        };
        let message = error.to_string();
        assert!(message.contains("processor settings resize"), "{message}");
    };
    let lfm2 = lfm2_vl();
    // 2-pixel patches: 262,144 in a tile of 1,024 pixels.
    refused(&lfm2, &overrides([("tile_size", json!(1024))]));
    refused(
        &lfm2,
        &overrides([
            ("min_image_tokens", json!(20_000)),
            ("max_image_tokens", json!(20_000)),
        ]),
    );
    refused(
        &qwen3_5(),
        &overrides([(
            "size",
            json!({"shortest_edge": 1 << 20, "longest_edge": 1 << 24}),
        )]),
    );
}

/// Whisper: 2 mel bins, windows of 10 frames, one layer on each side.
fn whisper() -> FilesSource {
    let mut b = Builder::new();
    b.affine("model.encoder.conv1", &[WIDTH, 2, 3]);
    b.affine("model.encoder.conv2", &[WIDTH, WIDTH, 3]);
    b.add("model.encoder.embed_positions.weight", &[5, WIDTH], 0.3);
    b.add("model.decoder.embed_tokens.weight", &[VOCAB, WIDTH], 0.3);
    b.add("model.decoder.embed_positions.weight", &[8, WIDTH], 0.3);
    for side in ["encoder", "decoder"] {
        let l = format!("model.{side}.layers.0");
        let attentions: &[&str] = match side {
            "encoder" => &["self_attn"],
            _ => &["self_attn", "encoder_attn"],
        };
        for attention in attentions {
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                b.affine(&format!("{l}.{attention}.{name}"), &[WIDTH, WIDTH]);
            }
            b.layer_norm(&format!("{l}.{attention}_layer_norm"), WIDTH);
        }
        b.affine(&format!("{l}.fc1"), &[12, WIDTH]);
        b.affine(&format!("{l}.fc2"), &[WIDTH, 12]);
        b.layer_norm(&format!("{l}.final_layer_norm"), WIDTH);
        b.layer_norm(&format!("model.{side}.layer_norm"), WIDTH);
    }
    let mut source = FilesSource::new();
    source.insert("model.safetensors", safetensors(&b.tensors));
    source.insert(
        "config.json",
        json!({"model_type": "whisper", "num_mel_bins": 2, "encoder_attention_heads": ENC_HEADS,
               "decoder_attention_heads": ENC_HEADS, "d_model": WIDTH, "vocab_size": VOCAB})
        .to_string(),
    );
    source.insert(
        "generation_config.json",
        json!({"decoder_start_token_id": 200, "eos_token_id": 201, "no_timestamps_token_id": 202,
               "is_multilingual": true, "lang_to_id": {"<|en|>": 203, "<|fr|>": 204},
               "task_to_id": {"transcribe": 205, "translate": 206}, "max_length": 8,
               "suppress_tokens": [1, 2], "begin_suppress_tokens": [3]})
        .to_string(),
    );
    source.insert(
        "preprocessor_config.json",
        json!({"feature_size": 2, "n_fft": 32, "hop_length": 160, "sampling_rate": 16000,
               "n_samples": 1600})
        .to_string(),
    );
    source.insert("tokenizer.json", tokenizer_json());
    source
}

fn load_speech(source: &FilesSource) -> Result<SpeechModel<CpuBackend>> {
    block_on(SpeechModel::load(source, CpuBackend, &f32_options()))
}

/// Two windows of a tone, in 8 kHz samples.
fn tone() -> Audio {
    let samples = (0..1500).map(|i| (i as f32 * 0.1).sin()).collect();
    Audio::new(samples, 8000).unwrap()
}

#[test]
fn hostile_speech_configs_do_not_panic() {
    check_files(
        "whisper",
        &whisper(),
        &[
            ("config.json", &["max_length", "eos_token_id"]),
            ("generation_config.json", &[]),
            ("preprocessor_config.json", &["chunk_length"]),
        ],
        |source| {
            let model = load_speech(source).map_err(|e| e.to_string())?;
            let options = TranscribeOptions::default();
            block_on(model.transcribe(&tone(), &options, |_| true)).map_err(|e| e.to_string())?;
            Ok(())
        },
    );
}

/// A mel window longer than the encoder's positions fails at the load, not
/// after the first window was computed.
#[test]
fn a_window_longer_than_the_encoder_is_refused() {
    let mut source = whisper();
    source.insert(
        "preprocessor_config.json",
        json!({"feature_size": 2, "n_fft": 32, "n_samples": 3200}).to_string(),
    );
    let error = load_speech(&source).err().unwrap().to_string();
    assert!(error.contains("encoder positions"), "{error}");
}

/// Token ids above 32 bits must not wrap to those of real tokens.
#[test]
fn token_ids_above_32_bits_are_not_truncated() {
    let mut source = whisper();
    let mut generation: Value =
        serde_json::from_slice(&source.0["generation_config.json"]).unwrap();
    generation["lang_to_id"]["<|de|>"] = json!((1u64 << 32) + 207);
    source.insert("generation_config.json", generation.to_string());
    assert_eq!(load_speech(&source).unwrap().languages(), ["en", "fr"]);
}

/// Windows without text can be stopped too.
#[test]
fn a_silent_transcription_can_be_stopped() {
    let model = load_speech(&whisper()).unwrap();
    // No token at all: the windows stay silent.
    let options = TranscribeOptions {
        language: Some("en".to_owned()),
        max_new_tokens: Some(0),
        ..TranscribeOptions::default()
    };
    let result = block_on(model.transcribe(&tone(), &options, |_| false)).unwrap();
    assert!(result.stopped);
    assert_eq!(result.segments.len(), 1);
    let result = block_on(model.transcribe(&tone(), &options, |_| true)).unwrap();
    assert!(!result.stopped);
    assert_eq!(result.segments.len(), 2);
}

fn bert() -> FilesSource {
    let mut b = Builder::new();
    for (name, rows) in [
        ("word_embeddings", VOCAB),
        ("position_embeddings", 32),
        ("token_type_embeddings", 2),
    ] {
        b.add(&format!("embeddings.{name}.weight"), &[rows, WIDTH], 0.3);
    }
    b.layer_norm("embeddings.LayerNorm", WIDTH);
    for i in 0..2 {
        let l = format!("encoder.layer.{i}");
        for name in ["self.query", "self.key", "self.value", "output.dense"] {
            b.affine(&format!("{l}.attention.{name}"), &[WIDTH, WIDTH]);
        }
        b.layer_norm(&format!("{l}.attention.output.LayerNorm"), WIDTH);
        b.affine(&format!("{l}.intermediate.dense"), &[12, WIDTH]);
        b.affine(&format!("{l}.output.dense"), &[WIDTH, 12]);
        b.layer_norm(&format!("{l}.output.LayerNorm"), WIDTH);
    }
    encoder_source(
        &b,
        json!({"model_type": "bert", "num_attention_heads": ENC_HEADS, "num_hidden_layers": 2,
               "hidden_size": WIDTH, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
               "max_position_embeddings": 32}),
    )
}

fn modernbert() -> FilesSource {
    let mut b = Builder::new();
    b.add("embeddings.tok_embeddings.weight", &[VOCAB, WIDTH], 0.3);
    b.norm("embeddings.norm.weight", WIDTH);
    for i in 0..2 {
        let l = format!("layers.{i}");
        if i > 0 {
            b.norm(&format!("{l}.attn_norm.weight"), WIDTH);
        }
        b.add(&format!("{l}.attn.Wqkv.weight"), &[3 * WIDTH, WIDTH], 0.3);
        b.add(&format!("{l}.attn.Wo.weight"), &[WIDTH, WIDTH], 0.3);
        b.norm(&format!("{l}.mlp_norm.weight"), WIDTH);
        b.add(&format!("{l}.mlp.Wi.weight"), &[24, WIDTH], 0.3);
        b.add(&format!("{l}.mlp.Wo.weight"), &[WIDTH, 12], 0.3);
    }
    b.norm("final_norm.weight", WIDTH);
    encoder_source(
        &b,
        json!({"model_type": "modernbert", "num_attention_heads": ENC_HEADS,
               "num_hidden_layers": 2, "hidden_size": WIDTH, "norm_eps": 1e-5,
               "local_attention": 4, "global_attn_every_n_layers": 2,
               "global_rope_theta": 160000.0, "local_rope_theta": 10000.0,
               "max_position_embeddings": 64}),
    )
}

fn model2vec() -> FilesSource {
    let mut b = Builder::new();
    b.add("embeddings", &[VOCAB, WIDTH], 0.3);
    encoder_source(
        &b,
        json!({"model_type": "model2vec", "normalize": true, "max_length": 16}),
    )
}

fn encoder_source(b: &Builder, config: Value) -> FilesSource {
    let mut source = FilesSource::new();
    source.insert("model.safetensors", safetensors(&b.tensors));
    source.insert("config.json", config.to_string());
    source.insert("tokenizer.json", tokenizer_json());
    source.insert(
        "tokenizer_config.json",
        json!({"model_max_length": 24}).to_string(),
    );
    source.insert(
        "sentence_bert_config.json",
        json!({"max_seq_length": 20}).to_string(),
    );
    source
}

/// Enough texts for several batches: each embedding is its text's.
#[test]
fn embeddings_of_many_texts_are_those_of_each() {
    let texts: Vec<String> = (0..250)
        .map(|i| format!("text {i} {}", "x".repeat(i % 12)))
        .collect();
    for source in [bert(), modernbert(), model2vec()] {
        let model = block_on(EncoderModel::load(&source, CpuBackend, &f32_options())).unwrap();
        let options = EmbedOptions::default();
        let all = block_on(model.embed(&texts, &options)).unwrap();
        for (i, text) in texts.iter().enumerate() {
            let one = block_on(model.embed(&[text], &options)).unwrap();
            let got = &all.data[i * all.dimensions..][..all.dimensions];
            assert!(max_diff(got, &one.data) < 1e-5, "{text}");
        }
    }
}

#[test]
fn hostile_encoder_configs_do_not_panic() {
    for (name, source) in [
        ("bert", bert()),
        ("modernbert", modernbert()),
        ("model2vec", model2vec()),
    ] {
        check_files(
            name,
            &source,
            &[
                ("config.json", &["sliding_window"]),
                ("tokenizer_config.json", &[]),
                ("sentence_bert_config.json", &[]),
            ],
            |source| {
                let model = block_on(EncoderModel::load(source, CpuBackend, &f32_options()))
                    .map_err(|e| e.to_string())?;
                let texts = ["a", "a longer text than the model reads"];
                let embeddings = block_on(model.embed(&texts, &EmbedOptions::default()))
                    .map_err(|e| e.to_string())?;
                assert_eq!(embeddings.len(), 2);
                Ok(())
            },
        );
    }
}

/// `num_hidden_layers: 0` with no layer in the file.
#[test]
fn a_bert_without_layers_is_refused() {
    let mut b = Builder::new();
    b.add("embeddings.word_embeddings.weight", &[VOCAB, WIDTH], 0.3);
    b.add("embeddings.position_embeddings.weight", &[32, WIDTH], 0.3);
    b.layer_norm("embeddings.LayerNorm", WIDTH);
    let source = encoder_source(
        &b,
        json!({"model_type": "bert", "num_attention_heads": 2, "num_hidden_layers": 0}),
    );
    assert!(block_on(EncoderModel::load(&source, CpuBackend, &f32_options())).is_err());
}

/// A vocabulary up to the last 32-bit id needs 2^32 vectors, which is 0 in
/// the `usize` of wasm32.
#[test]
fn a_static_model_without_a_vector_per_token_is_refused() {
    for id in [VOCAB as u32, u32::MAX] {
        let mut source = model2vec();
        let mut tokenizer: Value = serde_json::from_slice(&source.0["tokenizer.json"]).unwrap();
        tokenizer["model"]["vocab"]["zz"] = json!(id);
        source.insert("tokenizer.json", tokenizer.to_string());
        let error = block_on(EncoderModel::load(&source, CpuBackend, &f32_options()))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("vectors for a vocabulary"), "{error}");
    }
}

/// Qwen3.5 with a multi-token prediction head.
fn mtp() -> FilesSource {
    let mut source = qwen3_5_checkpoint();
    let mut b = Builder::new();
    b.tensors = tensors(&source);
    b.tensors.retain(|(name, ..)| !name.starts_with("mtp."));
    b.seed = 500;
    b.add("mtp.fc.weight", &[HIDDEN, 2 * HIDDEN], 0.2);
    for name in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
        b.add(&format!("mtp.{name}.weight"), &[HIDDEN], 0.2);
    }
    let l = "mtp.layers.0";
    for name in ["input_layernorm", "post_attention_layernorm"] {
        b.add(&format!("{l}.{name}.weight"), &[HIDDEN], 0.2);
    }
    for (name, rows) in [
        ("q_proj", 2 * HEADS * HEAD_DIM),
        ("k_proj", KV_HEADS * HEAD_DIM),
        ("v_proj", KV_HEADS * HEAD_DIM),
    ] {
        b.add(
            &format!("{l}.self_attn.{name}.weight"),
            &[rows, HIDDEN],
            0.2,
        );
    }
    b.add(
        &format!("{l}.self_attn.o_proj.weight"),
        &[HIDDEN, HEADS * HEAD_DIM],
        0.2,
    );
    for name in ["q_norm", "k_norm"] {
        b.add(&format!("{l}.self_attn.{name}.weight"), &[HEAD_DIM], 0.2);
    }
    b.add(&format!("{l}.mlp.gate_proj.weight"), &[FFN, HIDDEN], 0.2);
    b.add(&format!("{l}.mlp.up_proj.weight"), &[FFN, HIDDEN], 0.2);
    b.add(&format!("{l}.mlp.down_proj.weight"), &[HIDDEN, FFN], 0.2);
    // The head's own embeddings, which are optional.
    b.add("mtp.embed_tokens.weight", &[VOCAB, HIDDEN], 1.0);
    source.insert("model.safetensors", safetensors(&b.tensors));
    source
}

/// Greedy tokens of `source`, and how many of them were drafted.
fn draft(source: &FilesSource, speculative: Speculative) -> Result<(Vec<u32>, usize)> {
    let options = LoadOptions {
        mtp: true,
        ..f32_options()
    };
    let model = block_on(LanguageModel::load(source, CpuBackend, &options))?;
    let mut session = Session::new(Rc::new(model))?;
    let options = GenerateOptions {
        max_new_tokens: 24,
        ignore_stop_tokens: true,
        speculative,
        ..GenerateOptions::default()
    };
    let mut generation = session.tokens(vec![1, 2, 3], options)?;
    let mut tokens = Vec::new();
    while let Some(step) = block_on(generation.next())? {
        tokens.push(step.token);
    }
    Ok((tokens, generation.stats().drafted_tokens))
}

/// Drafting never changes the tokens, and corrupt weights of the head give
/// an error.
#[test]
fn hostile_mtp_heads_do_not_panic() {
    let source = mtp();
    let (plain, _) = draft(&source, Speculative::Off).unwrap();
    assert_eq!(plain.len(), 24);
    for speculative in [
        Speculative::MtpDraft(1),
        Speculative::MtpDraft(5),
        Speculative::Mtp,
    ] {
        let (tokens, drafted) = draft(&source, speculative).unwrap();
        assert_eq!(tokens, plain, "{speculative:?}");
        assert!(drafted > 0 || speculative == Speculative::Mtp);
    }
    let mut failures = Vec::new();
    each_shape(
        &source,
        |name| name.starts_with("mtp."),
        |what, source| {
            println!("{what}");
            let run = std::panic::AssertUnwindSafe(|| {
                if let Ok((tokens, _)) = draft(source, Speculative::MtpDraft(3)) {
                    assert_eq!(tokens, plain);
                }
            });
            if std::panic::catch_unwind(run).is_err() {
                failures.push(what);
            }
        },
    );
    assert!(failures.is_empty(), "panicked on:\n{}", failures.join("\n"));
}
