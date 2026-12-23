//! SmolVLM, SmolVLM2 and Idefics3 (`model_type: "idefics3"` or
//! `"smolvlm"`): a SigLIP encoder over square tiles, a pixel shuffle and a
//! linear projection into the language model.
//!
//! The processor follows `transformers`' `SmolVLMImageProcessor` (Pillow
//! backend) and `SmolVLMProcessor`: the image is resized so that its
//! longest edge is `size.longest_edge`, then to multiples of the tile size
//! (`max_image_size.longest_edge`), cut into tiles row by row, and the
//! whole image resized to one tile is appended (when there is more than
//! one tile). Each tile becomes `image_seq_len` tokens; the prompt names
//! the tiles with `<row_i_col_j>` and `<global-img>`. Video frames are
//! single tiles introduced by their timestamps (SmolVLM2).
//!
//! The pixel shuffle regroups each `s x s` block of encoder outputs into
//! one row. The encoder sees the patches in that block order (its
//! attention does not depend on the order; position ids follow each
//! patch), so the shuffle is a reshape of its output.

use webslm_core::size::{clamped, product};
use webslm_core::vision::{Image, Resample, Video, linspace_indices, resize};
use webslm_core::{ModelConfig, ProcessorConfig, WeightFormat, WeightSource};
use webslm_ops::{Backend, Gelu};

use super::tower::{SIGLIP_NAMES, TowerConfig, VisionTower};
use super::{
    EncoderInput, GROUPS, MAX_IMAGE_TOKENS, MediaOptions, Norm, Prepared, check_norm,
    check_setting, check_size, position_grid,
};
use crate::blocks::{Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// Largest image side the processor accepts after its first resize.
const MAX_IMAGE_SIZE: usize = 4096;

/// Largest longest edge the settings may ask for (images are capped at
/// [`MAX_IMAGE_SIZE`] after it).
const MAX_EDGE: usize = 1 << 20;

/// Most tiles of one image; the released checkpoints make 65 at most.
const MAX_TILES: u64 = 4096;

/// SmolVLM's processor settings.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Idefics3Processor {
    pub do_resize: bool,
    /// `size.longest_edge`.
    pub longest_edge: usize,
    pub do_image_splitting: bool,
    /// `max_image_size.longest_edge`: the tile size.
    pub tile: usize,
    pub resample: Resample,
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Tokens per tile.
    pub image_seq_len: usize,
    /// Video frames: longest edge, frame rate and frame count of the
    /// sampling (`video_preprocessor_config.json`).
    pub video_edge: usize,
    pub video_fps: f64,
    pub video_max_frames: usize,
}

impl Idefics3Processor {
    pub(crate) fn from_config(
        config: &ProcessorConfig,
        video: Option<&ProcessorConfig>,
        image_seq_len: usize,
    ) -> Result<Self> {
        let tile = config
            .nested_usize("max_image_size", "longest_edge")
            .unwrap_or(364);
        let (mean, std) = config.normalization([0.5; 3], [0.5; 3]);
        let video = video.unwrap_or(config);
        let processor = Self {
            do_resize: config.flag("do_resize", true),
            longest_edge: config
                .nested_usize("size", "longest_edge")
                .unwrap_or(tile.saturating_mul(4)),
            do_image_splitting: config.flag("do_image_splitting", true),
            tile,
            resample: config.resample(Resample::Lanczos),
            rescale: config.rescale(),
            mean,
            std,
            image_seq_len: config.usize("image_seq_len").unwrap_or(image_seq_len),
            video_edge: video
                .get("video_sampling")
                .and_then(|v| v.get("video_size"))
                .and_then(|v| v.get("longest_edge"))
                .and_then(serde_json::Value::as_u64)
                .map_or(tile, clamped),
            video_fps: video
                .get("video_sampling")
                .and_then(|v| v.get("fps"))
                .and_then(serde_json::Value::as_f64)
                .or_else(|| video.f64("fps"))
                .unwrap_or(1.0),
            video_max_frames: video
                .get("video_sampling")
                .and_then(|v| v.get("max_frames"))
                .and_then(serde_json::Value::as_u64)
                .map(clamped)
                .or_else(|| video.usize("num_frames"))
                .unwrap_or(64),
        };
        processor.check()?;
        Ok(processor)
    }

    /// Refuses settings no image can be prepared with.
    fn check(&self) -> Result<()> {
        check_setting("size.longest_edge", self.longest_edge, 1..=MAX_EDGE)?;
        check_setting("max_image_size.longest_edge", self.tile, 1..=MAX_IMAGE_SIZE)?;
        check_setting("image_seq_len", self.image_seq_len, 1..=MAX_IMAGE_TOKENS)?;
        check_setting(
            "video_sampling.video_size.longest_edge",
            self.video_edge,
            1..=MAX_EDGE,
        )?;
        check_setting(
            "video_sampling.max_frames",
            self.video_max_frames,
            1..=usize::MAX,
        )?;
        check_norm(&self.norm())
    }

    /// `(height, width)` after the first resize: longest edge to
    /// `longest_edge` (even sides), then capped at 4096.
    fn resized_size(&self, height: usize, width: usize) -> (usize, usize) {
        let (mut h, mut w) = longest_edge_size(height, width, self.longest_edge);
        let aspect = w as f64 / h as f64;
        if w >= h && w > MAX_IMAGE_SIZE {
            w = MAX_IMAGE_SIZE;
            h = (w as f64 / aspect) as usize;
        } else if h > w && h > MAX_IMAGE_SIZE {
            h = MAX_IMAGE_SIZE;
            w = (h as f64 * aspect) as usize;
        }
        (h.max(1), w.max(1))
    }

    /// `(height, width)` rounded up to multiples of the tile size, keeping
    /// the aspect ratio (`resize_for_vision_encoder`).
    fn tiled_size(&self, height: usize, width: usize) -> (usize, usize) {
        let t = self.tile;
        let aspect = width as f64 / height as f64;
        if width >= height {
            let w = width.div_ceil(t) * t;
            let h = (w as f64 / aspect) as usize;
            (h.div_ceil(t) * t, w)
        } else {
            let h = height.div_ceil(t) * t;
            let w = (h as f64 * aspect) as usize;
            (h, w.div_ceil(t) * t)
        }
    }

    fn norm(&self) -> Norm {
        Norm {
            rescale: self.rescale,
            mean: self.mean,
            std: self.std,
        }
    }

    fn resize_to(&self, image: &Image, height: usize, width: usize) -> Result<Image> {
        Ok(resize(image, width as u32, height as u32, self.resample)?)
    }

    /// The tiles of an image (row by row, then the whole image) and the
    /// tile grid, `(0, 0)` for a single tile.
    pub(crate) fn tiles(&self, image: &Image) -> Result<(Vec<Image>, usize, usize)> {
        let mut image = image.clone();
        if self.do_resize {
            let (h, w) = self.resized_size(image.height() as usize, image.width() as usize);
            image = self.resize_to(&image, h, w)?;
        }
        let t = self.tile;
        if !self.do_image_splitting {
            return Ok((vec![self.resize_to(&image, t, t)?], 0, 0));
        }
        let (h, w) = self.tiled_size(image.height() as usize, image.width() as usize);
        if h <= t && w <= t {
            return Ok((vec![self.resize_to(&image, h, w)?], 0, 0));
        }
        let (rows, cols) = self.grid(h, w)?;
        let image = self.resize_to(&image, h, w)?;
        let mut tiles = Vec::with_capacity(rows * cols + 1);
        for r in 0..rows {
            for c in 0..cols {
                tiles.push(image.crop((c * t) as u32, (r * t) as u32, t as u32, t as u32)?);
            }
        }
        tiles.push(self.resize_to(&image, t, t)?);
        Ok((tiles, rows, cols))
    }

    /// The rows and columns of tiles of an image of `h x w` pixels, refused
    /// when they are too many, or too large with the whole image after them.
    fn grid(&self, h: usize, w: usize) -> Result<(usize, usize)> {
        let t = self.tile;
        let (rows, cols) = (h.div_ceil(t), w.div_ceil(t));
        let tiles = product(&[rows, cols]);
        if tiles > MAX_TILES {
            return Err(webslm_core::Error::Media(format!(
                "a {w}x{h} image makes {rows}x{cols} tiles of {t} pixels (at most {MAX_TILES} in all)"
            ))
            .into());
        }
        check_size(rows * cols + 1, t, t, t)?;
        Ok((rows, cols))
    }

    /// The prompt of one tile: `image_seq_len` image tokens.
    fn image_tokens(&self) -> String {
        "<image>".repeat(self.image_seq_len)
    }

    /// The text replacing `<image>` for an image of `rows x cols` tiles.
    pub(crate) fn image_prompt(&self, rows: usize, cols: usize) -> String {
        const FAKE: &str = "<fake_token_around_image>";
        let tokens = self.image_tokens();
        let mut out = String::new();
        if rows == 0 && cols == 0 {
            out.push_str(FAKE);
            out.push_str("<global-img>");
            out.push_str(&tokens);
            out.push_str(FAKE);
            return out;
        }
        for r in 0..rows {
            for c in 0..cols {
                out.push_str(FAKE);
                out.push_str(&format!("<row_{}_col_{}>", r + 1, c + 1));
                out.push_str(&tokens);
            }
            out.push('\n');
        }
        out.push('\n');
        out.push_str(FAKE);
        out.push_str("<global-img>");
        out.push_str(&tokens);
        out.push_str(FAKE);
        out
    }

    /// The text replacing `<video>`: an introduction, each frame as a
    /// single tile after its timestamp, two newlines
    /// (`SmolVLMProcessor.replace_video_token`).
    pub(crate) fn video_prompt(&self, video: &Video) -> String {
        let frames = video.frames.len();
        let duration = video
            .duration
            .unwrap_or_else(|| video.timestamps.last().copied().unwrap_or(0.0))
            as u64;
        let mut out = format!(
            "You are provided the following series of {} frames from a {}:{:02}:{:02} [H:MM:SS] video.\n",
            number_words(frames),
            duration / 3600,
            duration / 60 % 60,
            duration % 60
        );
        for &t in &video.timestamps {
            let secs = t.max(0.0) as u64;
            out.push_str(&format!("\nFrame from {:02}:{:02}:", secs / 60, secs % 60));
            out.push_str(&self.image_prompt(0, 0));
        }
        out.push_str("\n\n");
        out
    }
}

/// `SmolVLMProcessor`'s default chat template, which it renders
/// conversations with videos with. Copied from huggingface/transformers
/// (`src/transformers/models/smolvlm/processing_smolvlm.py`,
/// `DEFAULT_CHAT_TEMPLATE`), licensed under Apache-2.0. See THIRD_PARTY.md.
pub(crate) const VIDEO_CHAT_TEMPLATE: &str = "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}{% if message['content'] is string %}{{': ' + message['content']}}{% else %}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% elif line['type'] == 'video' %}{{ '<video>' }}{% endif %}{% endfor %}{% endif %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";

/// `SmolVLMVideoProcessor.sample_frames`: `round(fps * duration)` frames
/// (at most `max_frames`) evenly spread, indices truncated, over the whole
/// video, or without its first and last second when the video is longer
/// than `max_frames` frames at `fps` plus those two seconds.
fn sample_frames(video: &Video, fps: f64, max_frames: usize) -> Video {
    let n = video.frames.len();
    let duration = video.length();
    let desired = ((fps * duration).round_ties_even() as usize).clamp(1, max_frames);
    let (mut start, mut end) = (0, n - 1);
    const SKIP_SECS: f64 = 1.0;
    if duration - 2.0 * SKIP_SECS > max_frames as f64 * fps {
        // First frame from the first second on, last one up to a second
        // before the end.
        start = video
            .timestamps
            .iter()
            .position(|&t| t >= SKIP_SECS)
            .unwrap_or(0);
        end = video
            .timestamps
            .iter()
            .rposition(|&t| t <= duration - SKIP_SECS)
            .unwrap_or(n - 1);
    }
    if start >= end {
        (start, end) = (0, n - 1);
    }
    video.select(&linspace_indices(start, end, desired, false))
}

/// `(height, width)` with the longest edge at `max_len` and even sides.
fn longest_edge_size(height: usize, width: usize, max_len: usize) -> (usize, usize) {
    let aspect = width as f64 / height as f64;
    let (h, w) = if width >= height {
        let h = (max_len as f64 / aspect) as usize;
        (h + h % 2, max_len)
    } else {
        let w = (max_len as f64 * aspect) as usize;
        (max_len, w + w % 2)
    };
    (h.max(1), w.max(1))
}

/// English words for a frame count, like `num2words` (cardinals up to
/// 999).
fn number_words(n: usize) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    match n {
        0..20 => ONES[n].to_owned(),
        20..100 => match n % 10 {
            0 => TENS[n / 10].to_owned(),
            r => format!("{}-{}", TENS[n / 10], ONES[r]),
        },
        100..1000 => match n % 100 {
            0 => format!("{} hundred", ONES[n / 100]),
            r => format!("{} hundred and {}", ONES[n / 100], number_words(r)),
        },
        _ => n.to_string(),
    }
}

/// Refuses tiles that do not split into patches of `patch` pixels grouped by
/// `scale`, or whose tokens are not the ones of the prompt.
fn check_tiles(processor: &Idefics3Processor, patch: usize, scale: usize) -> Result<()> {
    let tile = processor.tile;
    let group = patch * scale;
    if !tile.is_multiple_of(group) {
        return Err(ModelError::Weights(format!(
            "tiles of {tile} pixels do not split into {patch}-pixel patches grouped by {scale}"
        )));
    }
    check_size(1, tile, tile, patch)?;
    let tokens = (tile / group).pow(2);
    if tokens != processor.image_seq_len {
        return Err(ModelError::Weights(format!(
            "tiles of {tile} pixels make {tokens} tokens, not the {} of image_seq_len",
            processor.image_seq_len
        )));
    }
    Ok(())
}

/// The encoder, the projection and the processor of an Idefics3 model.
pub(crate) struct Idefics3<B: Backend> {
    patch: Linear<B>,
    /// `[num_positions, hidden]`, gathered by position id.
    positions: B::Weight,
    tower: VisionTower<B>,
    projection: Linear<B>,
    /// Pixel shuffle factor.
    scale: usize,
    patch_size: usize,
    /// Patches per side of the position grid.
    side: usize,
    pub(crate) processor: Idefics3Processor,
    /// The settings the processor was built from, for overrides.
    base: ProcessorConfig,
    video_base: Option<ProcessorConfig>,
    image_seq_len: usize,
}

impl<B: Backend> Idefics3<B> {
    pub(crate) async fn load<S: WeightSource>(
        config: &ModelConfig,
        processor_config: &ProcessorConfig,
        video: Option<&ProcessorConfig>,
        loader: &Loader<'_, S, B>,
    ) -> Result<Self> {
        let vision = config
            .get("vision_config")
            .ok_or_else(|| ModelError::Weights("no vision_config".to_owned()))?;
        let get = |key: &str| vision.get(key).and_then(serde_json::Value::as_u64);
        let heads = clamped(get("num_attention_heads").unwrap_or(12));
        let eps = vision
            .get("layer_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-6);
        let gelu = vision
            .get("hidden_act")
            .and_then(serde_json::Value::as_str)
            .and_then(Gelu::from_hidden_act)
            .unwrap_or(Gelu::Tanh);
        let scale = config
            .get("scale_factor")
            .and_then(serde_json::Value::as_u64)
            .map_or(2, clamped);
        check_setting("scale_factor", scale, GROUPS)?;
        let prefix = "model.vision_model";
        let num_layers = (0..)
            .take_while(|i| loader.has(&format!("{prefix}.encoder.layers.{i}.layer_norm1.weight")))
            .count();
        let patch =
            Linear::load_flattened(loader, &format!("{prefix}.embeddings.patch_embedding")).await?;
        let pos_name = format!("{prefix}.embeddings.position_embedding.weight");
        let positions = loader
            .with_format(WeightFormat::F32)
            .weight(&pos_name)
            .await?;
        let tower = VisionTower::load(
            loader,
            &TowerConfig {
                layers: &format!("{prefix}.encoder.layers"),
                num_layers,
                names: &SIGLIP_NAMES,
                heads,
                eps,
                gelu,
                post_norm: Some(&format!("{prefix}.post_layernorm")),
            },
        )
        .await?;
        let side = position_grid(loader, &pos_name, tower.hidden())?;
        let projection = Linear::load(loader, "model.connector.modality_projection.proj").await?;
        let in_channels = patch.in_features();
        let patch_size = (in_channels / 3).isqrt();
        if patch_size == 0
            || 3 * patch_size * patch_size != in_channels
            || patch.out_features() != tower.hidden()
            || projection.in_features() as u64 != product(&[tower.hidden(), scale, scale])
        {
            return Err(ModelError::Weights(format!(
                "inconsistent Idefics3 shapes: patch embedding {}x{in_channels}, encoder width {}, projection input {}",
                patch.out_features(),
                tower.hidden(),
                projection.in_features()
            )));
        }
        let image_size = get("image_size").map_or(side * patch_size, clamped);
        let image_side = image_size / patch_size;
        let image_seq_len = clamped(product(&[image_side, image_side]) / (scale * scale) as u64);
        let processor = Idefics3Processor::from_config(processor_config, video, image_seq_len)?;
        check_tiles(&processor, patch_size, scale)?;
        Ok(Self {
            patch,
            positions,
            tower,
            projection,
            scale,
            patch_size,
            side,
            processor,
            base: processor_config.clone(),
            video_base: video.cloned(),
            image_seq_len,
        })
    }

    /// Output width (the language model's hidden size).
    pub(crate) fn out_features(&self) -> usize {
        self.projection.out_features()
    }

    /// Every linear layer of the vision side.
    pub(crate) fn linears(&self) -> Vec<&Linear<B>> {
        let mut out = vec![&self.patch, &self.projection];
        out.extend(self.tower.linears());
        out
    }

    /// The processor with `options` applied.
    fn processor_for(&self, options: &MediaOptions) -> Result<Idefics3Processor> {
        let mut p = if options.overrides.is_empty() {
            self.processor.clone()
        } else {
            let video = self
                .video_base
                .as_ref()
                .map(|v| v.with_overrides(&options.overrides));
            let p = Idefics3Processor::from_config(
                &self.base.with_overrides(&options.overrides),
                video.as_ref(),
                self.image_seq_len,
            )?;
            check_tiles(&p, self.patch_size, self.scale)?;
            p
        };
        if let Some(edge) = options.longest_edge {
            p.longest_edge = edge.clamp(1, MAX_EDGE);
        }
        Ok(p)
    }

    /// Patches of one tile in pixel-shuffle block order, flattened in the
    /// convolution's `(channel, y, x)` order, and their position ids.
    fn patchify(&self, tile: &Image, norm: &Norm) -> (Vec<f32>, Vec<u32>) {
        let p = self.patch_size;
        let s = self.scale;
        let (h, w) = (tile.height() as usize, tile.width() as usize);
        let pixels = norm.apply(tile);
        let (gh, gw) = (h / p, w / p);
        let plane = h * w;
        let mut patches = Vec::with_capacity(gh * gw * 3 * p * p);
        let mut ids = Vec::with_capacity(gh * gw);
        let bucket = |idx: usize, n: usize| -> u32 {
            // `torch.bucketize(idx / n, arange(1 / side, 1, 1 / side), right=True)`.
            let frac = ((idx as f32) * (1.0 / n as f32)).min(1.0 - 1e-6);
            let step = 1.0 / self.side as f64;
            (1..self.side)
                .filter(|&k| ((k as f64 * step) as f32) <= frac)
                .count() as u32
        };
        for rg in 0..gh / s {
            for cg in 0..gw / s {
                for i in 0..s {
                    for j in 0..s {
                        let (r, c) = (rg * s + i, cg * s + j);
                        for ch in 0..3 {
                            for ky in 0..p {
                                let row = &pixels[ch * plane + (r * p + ky) * w + c * p..][..p];
                                patches.extend_from_slice(row);
                            }
                        }
                        ids.push(bucket(r, gh) * self.side as u32 + bucket(c, gw));
                    }
                }
            }
        }
        (patches, ids)
    }

    /// Preprocesses an image: its tiles and prompt.
    pub(crate) fn prepare_image(&self, image: &Image, options: &MediaOptions) -> Result<Prepared> {
        let p = self.processor_for(options)?;
        let (tiles, rows, cols) = p.tiles(image)?;
        Ok(Prepared {
            prompt: p.image_prompt(rows, cols),
            runs: vec![p.image_seq_len; tiles.len()],
            input: EncoderInput::Tiles(tiles, p.norm()),
            grids: Vec::new(),
        })
    }

    /// Preprocesses video frames (sampled to the configured rate and
    /// count): one tile per frame.
    pub(crate) fn prepare_video(&self, video: &Video, options: &MediaOptions) -> Result<Prepared> {
        let p = self.processor_for(options)?;
        let max_frames = options.max_frames.unwrap_or(p.video_max_frames).max(1);
        let video = sample_frames(video, options.fps.unwrap_or(p.video_fps), max_frames);
        let t = p.tile;
        let mut tiles = Vec::with_capacity(video.frames.len());
        for frame in &video.frames {
            // `SmolVLMVideoProcessor.resize`: longest edge to the video
            // size (even sides), then to one square tile.
            let (h, w) = longest_edge_size(
                frame.height() as usize,
                frame.width() as usize,
                p.video_edge.min(MAX_IMAGE_SIZE),
            );
            let frame = resize(frame, w as u32, h as u32, p.resample)?;
            tiles.push(resize(&frame, t as u32, t as u32, p.resample)?);
        }
        Ok(Prepared {
            prompt: p.video_prompt(&video),
            runs: vec![p.image_seq_len; tiles.len()],
            input: EncoderInput::Tiles(tiles, p.norm()),
            grids: Vec::new(),
        })
    }

    /// Encodes the tiles of `input`: one `[image_seq_len, out_features]`
    /// tensor per tile.
    pub(crate) fn encode(&self, b: &B, input: &EncoderInput) -> Result<Vec<B::Tensor>> {
        let EncoderInput::Tiles(tiles, norm) = input else {
            return Err(ModelError::State("not an Idefics3 input".to_owned()));
        };
        let hidden = self.tower.hidden();
        let s2 = self.scale * self.scale;
        // Tiles go through the encoder in groups, which bounds the size of
        // the intermediate activations.
        const GROUP_PATCHES: usize = 4096;
        let mut outputs = Vec::with_capacity(tiles.len());
        let mut at = 0;
        while at < tiles.len() {
            let mut patches = Vec::new();
            let mut ids = Vec::new();
            let mut segments = Vec::new();
            while at < tiles.len() && (segments.is_empty() || ids.len() < GROUP_PATCHES) {
                let (p, i) = self.patchify(&tiles[at], norm);
                segments.push(i.len());
                patches.extend(p);
                ids.extend(i);
                at += 1;
            }
            let n = ids.len();
            let x = b
                .tensor(&patches, [n, self.patch.in_features()])
                .map_err(backend)?;
            drop(patches);
            let x = self.patch.forward(b, &x)?;
            let pos = b.embedding(&self.positions, &ids).map_err(backend)?;
            let x = b.add(&x, &pos).map_err(backend)?;
            let y = self.tower.forward(b, &x, &segments, None)?;
            let shuffled = b.reshape(&y, [n / s2, s2 * hidden]).map_err(backend)?;
            let projected = self.projection.forward(b, &shuffled)?;
            let mut row = 0;
            for len in segments {
                outputs.push(b.slice_rows(&projected, row, len / s2).map_err(backend)?);
                row += len / s2;
            }
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor() -> Idefics3Processor {
        Idefics3Processor {
            do_resize: true,
            longest_edge: 2048,
            do_image_splitting: true,
            tile: 512,
            resample: Resample::Lanczos,
            rescale: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
            image_seq_len: 64,
            video_edge: 512,
            video_fps: 1.0,
            video_max_frames: 64,
        }
    }

    #[test]
    fn sizes_follow_the_processor() {
        let p = processor();
        // Landscape: longest edge to 2048, height even.
        assert_eq!(p.resized_size(480, 640), (1536, 2048));
        assert_eq!(p.resized_size(333, 500), (1364, 2048));
        assert_eq!(p.tiled_size(1364, 2048), (1536, 2048));
        // Portrait.
        assert_eq!(p.resized_size(640, 480), (2048, 1536));
        assert_eq!(p.tiled_size(2048, 1535), (2048, 1536));
        // The largest image of the released checkpoints, and tiles just
        // under its size: rounded up, twice as wide and as high.
        assert_eq!(p.grid(4096, 4096).unwrap(), (8, 8));
        let p = Idefics3Processor { tile: 4032, ..p };
        assert_eq!(p.tiled_size(4096, 4096), (8064, 8064));
        let refused = p.grid(8064, 8064).unwrap_err().to_string();
        assert!(refused.contains("pixels in all"), "{refused}");
    }

    #[test]
    fn prompts_name_tiles_and_frames() {
        let mut p = processor();
        p.image_seq_len = 2;
        assert_eq!(
            p.image_prompt(0, 0),
            "<fake_token_around_image><global-img><image><image><fake_token_around_image>"
        );
        let split = p.image_prompt(1, 2);
        assert!(split.starts_with(
            "<fake_token_around_image><row_1_col_1><image><image><fake_token_around_image><row_1_col_2>"
        ));
        assert!(split.ends_with(
            "\n\n<fake_token_around_image><global-img><image><image><fake_token_around_image>"
        ));
        let frame = Image::from_rgb(1, 1, vec![0, 0, 0]).unwrap();
        let video = Video::new(vec![frame.clone(), frame], vec![0.0, 61.0], Some(75.0)).unwrap();
        let prompt = p.video_prompt(&video);
        assert!(prompt.starts_with(
            "You are provided the following series of two frames from a 0:01:15 [H:MM:SS] video.\n\nFrame from 00:00:<fake"
        ));
        assert!(prompt.contains("\nFrame from 01:01:<fake"));
        assert!(prompt.ends_with("<fake_token_around_image>\n\n"));
        assert_eq!(number_words(21), "twenty-one");
        assert_eq!(number_words(64), "sixty-four");
    }
}
