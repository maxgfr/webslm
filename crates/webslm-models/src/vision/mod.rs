//! Vision-language models: the image and video side.
//!
//! A [`VisionModel`] holds a model family's processor (resizing, tiling,
//! patching, the text that replaces each image placeholder of the chat
//! template), its vision encoder and its projection into the language
//! model:
//!
//! 1. [`VisionModel::prepare`] turns an image or video (decoded pixels,
//!    [`Media`]) into a [`PreparedMedia`]: the encoder's inputs, the prompt
//!    text of its tokens and the length of each run of image tokens;
//! 2. [`VisionModel::expand_prompt`] puts those prompts in place of the
//!    placeholders the chat template rendered;
//! 3. [`VisionModel::encode`] runs the encoder: one `[tokens, hidden]`
//!    tensor per run, spliced into the language model's input
//!    ([`TextModel::add_media`](crate::TextModel::add_media)).
//!
//! Families: SmolVLM / SmolVLM2 / Idefics3 (`idefics3`, `smolvlm`;
//! images and videos), LFM2-VL / LFM2.5-VL (`lfm2_vl`; images) and the
//! vision of Qwen3.5 (`qwen3_5` with `model.visual.*` weights; images and
//! videos, multimodal RoPE positions).

mod idefics3;
mod lfm2_vl;
mod qwen;
mod tower;

use std::ops::RangeInclusive;

use serde_json::{Map, Value};
use webslm_core::size::product;
use webslm_core::vision::{Image, Media};
use webslm_core::{ModelConfig, ProcessorConfig, WeightSource};
use webslm_ops::Backend;

use crate::blocks::{Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// Options of [`VisionModel::prepare`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaOptions {
    /// Most video frames kept, evenly spread over the video; `None` uses
    /// the processor's default.
    pub max_frames: Option<usize>,
    /// Video frames kept per second of video (at most `max_frames`);
    /// `None` uses the processor's rate.
    pub fps: Option<f64>,
    /// Longest image side the processor scales images to, in place of the
    /// checkpoint's setting (SmolVLM's `size.longest_edge`): smaller
    /// values give fewer tiles, fewer tokens and a faster encoding.
    pub longest_edge: Option<usize>,
    /// Processor settings replacing the checkpoint's (keys of
    /// `preprocessor_config.json`, e.g. `{"max_image_tokens": 64}` for
    /// LFM2-VL or `{"size": {"shortest_edge": 65536, "longest_edge":
    /// 262144}}` for Qwen3.5).
    pub overrides: Map<String, Value>,
}

/// Rescale and normalization of an image's pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Norm {
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Norm {
    /// Channel-first normalized values of `image`.
    pub(crate) fn apply(&self, image: &Image) -> Vec<f32> {
        webslm_core::vision::normalize(image, self.rescale, self.mean, self.std)
    }
}

/// Values of a patch size, in pixels.
const PATCHES: RangeInclusive<usize> = 1..=1024;
/// Values of the factor by which patches are grouped into one token.
const GROUPS: RangeInclusive<usize> = 1..=64;
/// Most tokens an image, or one of its tiles, may take.
const MAX_IMAGE_TOKENS: usize = 1 << 16;

/// Most patches the encoder may take at once: attention grows with their
/// square. Qwen's default pixel budget makes exactly this many.
const MAX_PATCHES: u64 = 1 << 16;
/// Most pixels an image may be resized to, all its tiles together: each takes
/// up to 30 bytes until it is encoded.
const MAX_PIXELS: u64 = 1 << 25;

/// Refuses to resize an image to `tiles` tiles of `height x width` pixels,
/// each encoded in patches of `patch` pixels, when that would exhaust memory:
/// settings that are plausible one by one multiply.
fn check_size(tiles: usize, height: usize, width: usize, patch: usize) -> Result<()> {
    let patches = product(&[height / patch, width / patch]);
    if patches <= MAX_PATCHES && product(&[tiles, height, width]) <= MAX_PIXELS {
        return Ok(());
    }
    Err(webslm_core::Error::Media(format!(
        "the processor settings resize an image to {tiles} x {width}x{height} pixels \
         ({patches} patches each; at most {MAX_PATCHES}, and {MAX_PIXELS} pixels in all)"
    ))
    .into())
}

/// Refuses a processor setting outside `range`: sizes are divided by some
/// of them and multiplied by others, so a corrupt value would divide by
/// zero, wrap in 32 bits or exhaust memory.
fn check_setting(name: &str, value: usize, range: RangeInclusive<usize>) -> Result<()> {
    if range.contains(&value) {
        return Ok(());
    }
    Err(webslm_core::Error::Media(format!(
        "processor setting {name} = {value} (expected {} to {})",
        range.start(),
        range.end()
    ))
    .into())
}

/// Refuses a normalization that yields no number (a zero deviation).
fn check_norm(norm: &Norm) -> Result<()> {
    let finite = |v: &[f32; 3]| v.iter().all(|v| v.is_finite());
    if norm.rescale.is_finite()
        && finite(&norm.mean)
        && finite(&norm.std)
        && norm.std.iter().all(|&v| v != 0.0)
    {
        return Ok(());
    }
    Err(webslm_core::Error::Media(format!("processor normalization {norm:?}")).into())
}

/// The side of the square grid whose position embeddings tensor `name`
/// holds (`[side * side, hidden]`).
fn position_grid<S: WeightSource, B: Backend>(
    loader: &Loader<'_, S, B>,
    name: &str,
    hidden: usize,
) -> Result<usize> {
    let shape = loader.shape(name)?;
    let side = shape.first().map_or(0, |&n| n.isqrt());
    if side == 0 || shape[..] != [side * side, hidden] {
        return Err(ModelError::Weights(format!(
            "`{name}` has shape {shape:?}, expected a square grid of positions of width {hidden}"
        )));
    }
    Ok(side)
}

/// Whether a medium is an image or a video.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// One image.
    Image,
    /// Video frames.
    Video,
}

/// What the encoder of a family reads, kept on the host until encoding.
pub(crate) enum EncoderInput {
    /// Images encoded one by one: square tiles (Idefics3), tiles and
    /// thumbnails (LFM2-VL).
    Tiles(Vec<Image>, Norm),
    /// Patch groups with their grids (Qwen): an image, or two frames.
    Qwen(Vec<qwen::QwenPatches>),
}

/// A family's preprocessing result.
pub(crate) struct Prepared {
    pub prompt: String,
    pub runs: Vec<usize>,
    pub input: EncoderInput,
    /// Per run, the `(t, h, w)` token grid for M-RoPE positions (empty for
    /// families without M-RoPE).
    pub grids: Vec<[usize; 3]>,
}

/// An image or video preprocessed for one model: the encoder's inputs and
/// the prompt text of its tokens.
pub struct PreparedMedia {
    kind: MediaKind,
    fingerprint: u64,
    inner: Prepared,
}

impl PreparedMedia {
    /// Image or video.
    pub fn kind(&self) -> MediaKind {
        self.kind
    }

    /// The text that replaces the placeholder of the chat template.
    pub fn prompt(&self) -> &str {
        &self.inner.prompt
    }

    /// Number of image tokens of each run, in prompt order.
    pub fn runs(&self) -> &[usize] {
        &self.inner.runs
    }

    /// Fingerprint of the pixels (with the preprocessing settings that
    /// change the tokens).
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Key of run `index`: tells cached image tokens apart.
    pub fn run_key(&self, index: usize) -> u64 {
        self.fingerprint ^ (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
}

enum Family<B: Backend> {
    Idefics3(idefics3::Idefics3<B>),
    Lfm2Vl(lfm2_vl::Lfm2Vl<B>),
    Qwen(qwen::QwenVision<B>),
}

/// The vision side of a vision-language model.
pub struct VisionModel<B: Backend> {
    family: Family<B>,
    image_token: u32,
    video_token: Option<u32>,
    image_placeholder: &'static str,
    video_placeholder: &'static str,
    videos: bool,
}

fn token_id(config: &ModelConfig, key: &str) -> Option<u32> {
    config
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}

impl<B: Backend> VisionModel<B> {
    /// Loads the vision side of `config`'s checkpoint, or `None` when the
    /// architecture has none. `processor` holds `preprocessor_config.json`
    /// and `processor_config.json`, `video` the video processor's settings
    /// when the checkpoint has them.
    pub async fn load<S: WeightSource>(
        config: &ModelConfig,
        processor: &ProcessorConfig,
        video: Option<&ProcessorConfig>,
        loader: &Loader<'_, S, B>,
    ) -> Result<Option<Self>> {
        let missing = |what: &str| ModelError::Weights(format!("config.json has no {what}"));
        match config.model_type.as_str() {
            "idefics3" | "smolvlm" => {
                let family = idefics3::Idefics3::load(config, processor, video, loader).await?;
                Ok(Some(Self {
                    family: Family::Idefics3(family),
                    image_token: token_id(config, "image_token_id")
                        .ok_or_else(|| missing("image_token_id"))?,
                    video_token: None,
                    image_placeholder: "<image>",
                    video_placeholder: "<video>",
                    videos: takes_videos(config),
                }))
            }
            "lfm2_vl" => {
                let family = lfm2_vl::Lfm2Vl::load(config, processor, loader).await?;
                Ok(Some(Self {
                    family: Family::Lfm2Vl(family),
                    image_token: token_id(config, "image_token_id")
                        .ok_or_else(|| missing("image_token_id"))?,
                    video_token: None,
                    image_placeholder: "<image>",
                    video_placeholder: "<video>",
                    videos: takes_videos(config),
                }))
            }
            "qwen3_5" if loader.has("model.visual.patch_embed.proj.weight") => {
                let family = qwen::QwenVision::load(config, processor, video, loader).await?;
                Ok(Some(Self {
                    family: Family::Qwen(family),
                    image_token: token_id(config, "image_token_id")
                        .ok_or_else(|| missing("image_token_id"))?,
                    video_token: token_id(config, "video_token_id"),
                    image_placeholder: "<|image_pad|>",
                    // Like `transformers`, the template's own `<|vision_start|>` and
                    // `<|vision_end|>` stay around the frames' blocks.
                    video_placeholder: "<|video_pad|>",
                    videos: takes_videos(config),
                }))
            }
            _ => Ok(None),
        }
    }

    /// Width of the embeddings [`VisionModel::encode`] returns.
    pub fn out_features(&self) -> usize {
        match &self.family {
            Family::Idefics3(f) => f.out_features(),
            Family::Lfm2Vl(f) => f.out_features(),
            Family::Qwen(f) => f.out_features(),
        }
    }

    /// Every linear layer of the encoder and projection.
    pub fn linears(&self) -> Vec<&Linear<B>> {
        match &self.family {
            Family::Idefics3(f) => f.linears(),
            Family::Lfm2Vl(f) => f.linears(),
            Family::Qwen(f) => f.linears(),
        }
    }

    /// The chat template the processor renders conversations with videos
    /// with, in place of the checkpoint's: SmolVLM's processor switches to
    /// its default template, the checkpoints' render no video parts.
    pub fn video_chat_template(&self) -> Option<&'static str> {
        match self.family {
            Family::Idefics3(_) => Some(idefics3::VIDEO_CHAT_TEMPLATE),
            _ => None,
        }
    }

    /// Whether the model takes videos (see [`takes_videos`]).
    pub fn supports_video(&self) -> bool {
        self.videos
    }

    /// Token ids that stand for image or video content in the prompt.
    pub fn media_token_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.image_token];
        ids.extend(self.video_token.filter(|&v| v != self.image_token));
        ids
    }

    /// What the chat template renders for an image or a video part.
    pub fn placeholder(&self, kind: MediaKind) -> &'static str {
        match kind {
            MediaKind::Image => self.image_placeholder,
            MediaKind::Video => self.video_placeholder,
        }
    }

    /// Preprocesses an image or video (CPU work on the host).
    pub fn prepare(&self, media: &Media, options: &MediaOptions) -> Result<PreparedMedia> {
        let (kind, inner) = match (&self.family, media) {
            (Family::Idefics3(f), Media::Image(image)) => {
                (MediaKind::Image, f.prepare_image(image, options)?)
            }
            (Family::Idefics3(f), Media::Video(video)) => {
                (MediaKind::Video, f.prepare_video(video, options)?)
            }
            (Family::Lfm2Vl(f), Media::Image(image)) => {
                (MediaKind::Image, f.prepare_image(image, options)?)
            }
            (Family::Lfm2Vl(_), Media::Video(_)) => {
                return Err(webslm_core::Error::Media(
                    "LFM2-VL takes images, not videos (pass frames as images)".to_owned(),
                )
                .into());
            }
            (Family::Qwen(f), Media::Image(image)) => {
                (MediaKind::Image, f.prepare_image(image, options)?)
            }
            (Family::Qwen(f), Media::Video(video)) => {
                (MediaKind::Video, f.prepare_video(video, options)?)
            }
        };
        // Settings that change the tokens change the key.
        let settings = format!(
            "{:?}/{:?}/{:?}/{}",
            options.max_frames,
            options.fps,
            options.longest_edge,
            Value::Object(options.overrides.clone())
        );
        let fingerprint = media.fingerprint() ^ fnv(settings.as_bytes()).rotate_left(17);
        Ok(PreparedMedia {
            kind,
            fingerprint,
            inner,
        })
    }

    /// Replaces the placeholders of a rendered prompt, in order, with the
    /// prompts of `media` (in the order of the message parts). Fails when
    /// the counts differ.
    pub fn expand_prompt(&self, rendered: &str, media: &[PreparedMedia]) -> Result<String> {
        let mut out = String::with_capacity(rendered.len());
        let mut rest = rendered;
        for (i, m) in media.iter().enumerate() {
            let placeholder = self.placeholder(m.kind);
            let Some(at) = rest.find(placeholder) else {
                return Err(ModelError::State(format!(
                    "the prompt has no placeholder `{placeholder}` for {} {} of the conversation",
                    match m.kind {
                        MediaKind::Image => "image",
                        MediaKind::Video => "video",
                    },
                    i + 1
                )));
            };
            out.push_str(&rest[..at]);
            out.push_str(m.prompt());
            rest = &rest[at + placeholder.len()..];
        }
        out.push_str(rest);
        Ok(out)
    }

    /// Runs the encoder and projection: one `[tokens, out_features]` tensor
    /// per run of [`PreparedMedia::runs`].
    pub fn encode(&self, b: &B, media: &PreparedMedia) -> Result<Vec<B::Tensor>> {
        let out = match &self.family {
            Family::Idefics3(f) => f.encode(b, &media.inner.input)?,
            Family::Lfm2Vl(f) => f.encode(b, &media.inner.input)?,
            Family::Qwen(f) => f.encode(b, &media.inner.input)?,
        };
        // Without separators in the prompt, the tiles of an image are one run.
        let out = match media.runs() {
            [_] if out.len() > 1 => {
                vec![b.concat_rows(&out).map_err(backend)?]
            }
            _ => out,
        };
        if out.len() != media.runs().len() {
            return Err(ModelError::State(format!(
                "the encoder returned {} runs, the prompt has {}",
                out.len(),
                media.runs().len()
            )));
        }
        for (tensor, &tokens) in out.iter().zip(media.runs()) {
            let rows = b.shape(tensor)[0];
            if rows != tokens {
                return Err(ModelError::State(format!(
                    "the encoder returned {rows} embeddings for {tokens} image tokens"
                )));
            }
        }
        Ok(out)
    }

    /// M-RoPE positions of run `run` (three axes, axis-major) when its
    /// first token would sit at text position `start`, and the shift of
    /// the positions after it; `None` for models without M-RoPE.
    pub fn mrope_positions(
        &self,
        media: &PreparedMedia,
        run: usize,
        start: i64,
    ) -> Option<(Vec<u32>, i64)> {
        let [t, h, w] = *media.inner.grids.get(run)?;
        let n = t * h * w;
        let start = start.max(0) as u32;
        let mut positions = vec![0u32; 3 * n];
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    let i = (ti * h + hi) * w + wi;
                    positions[i] = start + ti as u32;
                    positions[n + i] = start + hi as u32;
                    positions[2 * n + i] = start + wi as u32;
                }
            }
        }
        let advance = t.max(h).max(w) as i64;
        Some((positions, advance - n as i64))
    }
}

/// Whether `config` describes a vision-language checkpoint webslm can run
/// with its vision side.
pub fn has_vision(config: &ModelConfig) -> bool {
    match config.model_type.as_str() {
        "idefics3" | "smolvlm" | "lfm2_vl" => true,
        // Only checkpoints with the vision weights load it (see
        // [`VisionModel::load`]).
        "qwen3_5" => config.get("vision_config").is_some(),
        _ => false,
    }
}

/// Whether the processor of `config`'s vision-language checkpoint takes
/// videos, as in `transformers`: SmolVLM2 (`smolvlm`, `SmolVLMProcessor`)
/// and Qwen3.5 do; SmolVLM (`idefics3`, whose `Idefics3Processor` reads
/// images only) and LFM2-VL do not.
pub fn takes_videos(config: &ModelConfig) -> bool {
    matches!(config.model_type.as_str(), "smolvlm" | "qwen3_5") && has_vision(config)
}

/// FNV-1a of `bytes`.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The runs of media tokens in `ids`: `(start, len)` of each maximal run of
/// ids in `media_ids`.
pub fn media_runs(ids: &[u32], media_ids: &[u32]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if media_ids.contains(&ids[i]) {
            let start = i;
            while i < ids.len() && media_ids.contains(&ids[i]) {
                i += 1;
            }
            runs.push((start, i - start));
        } else {
            i += 1;
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_the_size_of_resized_images() {
        // SmolVLM's 65 tiles, Qwen's largest image.
        for (tiles, side) in [(65, 512), (1, 4096)] {
            assert!(check_size(tiles, side, side, 16).is_ok(), "{tiles} {side}");
        }
        // Too many patches at once, too many pixels in all, and products that
        // wrap in 64 bits.
        for (tiles, height, width, patch) in [
            (1, 4112, 4096, 16),
            (10, 4096, 4096, 16),
            (1, 8192, 8192, 1024),
            (usize::MAX, usize::MAX, usize::MAX, 1),
        ] {
            let checked = check_size(tiles, height, width, patch);
            assert!(checked.is_err(), "{tiles} x {width}x{height}");
        }
    }

    #[test]
    fn finds_runs_of_media_tokens() {
        let ids = [1, 9, 9, 2, 9, 3, 8, 8, 9];
        assert_eq!(media_runs(&ids, &[9]), [(1, 2), (4, 1), (8, 1)]);
        assert_eq!(media_runs(&ids, &[8, 9]), [(1, 2), (4, 1), (6, 3)]);
        assert!(media_runs(&ids, &[7]).is_empty());
    }

    fn config(model_type: &str, extra: &str) -> ModelConfig {
        ModelConfig::from_json(&format!(r#"{{"model_type": "{model_type}"{extra}}}"#)).unwrap()
    }

    #[test]
    fn only_smolvlm2_and_qwen35_take_videos() {
        // SmolVLM2: `SmolVLMProcessor` samples videos.
        assert!(takes_videos(&config("smolvlm", "")));
        assert!(takes_videos(&config("qwen3_5", r#", "vision_config": {}"#)));
        // SmolVLM: `Idefics3Processor` reads images only.
        assert!(has_vision(&config("idefics3", "")));
        assert!(!takes_videos(&config("idefics3", "")));
        assert!(!takes_videos(&config("lfm2_vl", "")));
        // Text-only checkpoints.
        assert!(!takes_videos(&config("qwen3_5", "")));
        assert!(!takes_videos(&config("llama", "")));
    }
}
