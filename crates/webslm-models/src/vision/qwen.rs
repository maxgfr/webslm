//! Qwen3.5 vision (`model_type: "qwen3_5"` checkpoints with a
//! `vision_config`, the Qwen3-VL design): a ViT over 16-pixel patches of
//! two frames (a Conv3d, a matmul here), a learned position grid
//! interpolated to each image, 2-D rotary embeddings in attention, and a
//! merger that concatenates each 2x2 block of patches through a GELU MLP.
//!
//! The processor follows `transformers`' `Qwen2VLImageProcessor` (Pillow
//! backend) and `Qwen3VLVideoProcessor`: `smart_resize` to multiples of 32
//! pixels within the configured pixel budget, patches in merge-block
//! order. An image becomes `<|image_pad|>` tokens; a video becomes, for
//! each pair of frames, `<t seconds><|vision_start|>` and its tokens.
//! The language model places those tokens with multimodal RoPE: a block
//! of `h x w` tokens takes positions `(t, start + row, start + column)`
//! and advances the text positions by `max(h, w)`.

use webslm_core::size::{clamped, product};
use webslm_core::vision::{Image, MAX_RESIZED_PIXELS, Resample, Video, normalize, resize};
use webslm_core::{ModelConfig, ProcessorConfig, WeightSource};
use webslm_ops::{Backend, Gelu, Rope};

use super::tower::{QWEN_NAMES, TowerConfig, VisionTower};
use super::{
    EncoderInput, GROUPS, MediaOptions, Norm, PATCHES, Prepared, check_norm, check_setting,
    check_size, position_grid,
};
use crate::blocks::{LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// One image or frame group: patches in merge-block order, flattened as
/// `(channel, frame, y, x)`, and the patch grid.
pub(crate) struct QwenPatches {
    pub patches: Vec<f32>,
    /// `(t, h, w)` in patches.
    pub grid: [usize; 3],
}

/// Settings of one of the processors (image or video).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QwenProcessor {
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub resample: Resample,
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Video only: frames per second to sample at and the frame bounds.
    pub fps: f64,
    pub min_frames: usize,
    pub max_frames: usize,
}

impl QwenProcessor {
    fn from_config(
        config: &ProcessorConfig,
        vision: &serde_json::Value,
        video: bool,
    ) -> Result<Self> {
        let from_vision = |key: &str| {
            vision
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .map(clamped)
        };
        let (mean, std) = config.normalization([0.5; 3], [0.5; 3]);
        let default_max = if video {
            768 * 32 * 32
        } else {
            16384 * 32 * 32
        };
        let processor = Self {
            patch: config
                .usize("patch_size")
                .or_else(|| from_vision("patch_size"))
                .unwrap_or(16),
            temporal: config
                .usize("temporal_patch_size")
                .or_else(|| from_vision("temporal_patch_size"))
                .unwrap_or(2),
            merge: config
                .usize("merge_size")
                .or_else(|| from_vision("spatial_merge_size"))
                .unwrap_or(2),
            min_pixels: config
                .nested_usize("size", "shortest_edge")
                .or_else(|| config.usize("min_pixels"))
                .unwrap_or(65536),
            max_pixels: config
                .nested_usize("size", "longest_edge")
                .or_else(|| config.usize("max_pixels"))
                .unwrap_or(default_max),
            resample: config.resample(Resample::Bicubic),
            rescale: config.rescale(),
            mean,
            std,
            fps: config.f64("fps").unwrap_or(2.0),
            min_frames: config.usize("min_frames").unwrap_or(4),
            max_frames: config.usize("max_frames").unwrap_or(768),
        };
        processor.check()?;
        Ok(processor)
    }

    /// Refuses settings no image can be prepared with.
    fn check(&self) -> Result<()> {
        check_setting("patch_size", self.patch, PATCHES)?;
        check_setting("temporal_patch_size", self.temporal, GROUPS)?;
        check_setting("merge_size", self.merge, GROUPS)?;
        check_setting(
            "size.shortest_edge",
            self.min_pixels,
            0..=MAX_RESIZED_PIXELS as usize,
        )?;
        check_norm(&Norm {
            rescale: self.rescale,
            mean: self.mean,
            std: self.std,
        })
    }

    /// `(height, width)`: multiples of `patch * merge` within the pixel
    /// budget, close to the aspect ratio (`smart_resize`).
    pub(crate) fn smart_size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        let f = self.patch * self.merge;
        let (hf, wf) = (height as f64, width as f64);
        if hf.max(wf) / hf.min(wf) > 200.0 {
            return Err(webslm_core::Error::Media(format!(
                "a {width}x{height} image is too elongated (aspect ratio over 200)"
            ))
            .into());
        }
        let mut h = ((hf / f as f64).round_ties_even() as usize) * f;
        let mut w = ((wf / f as f64).round_ties_even() as usize) * f;
        if product(&[h, w]) > self.max_pixels as u64 {
            let beta = (hf * wf / self.max_pixels as f64).sqrt();
            h = ((hf / beta / f as f64).floor() as usize * f).max(f);
            w = ((wf / beta / f as f64).floor() as usize * f).max(f);
        } else if product(&[h, w]) < self.min_pixels as u64 {
            let beta = (self.min_pixels as f64 / (hf * wf)).sqrt();
            h = (hf * beta / f as f64).ceil() as usize * f;
            w = (wf * beta / f as f64).ceil() as usize * f;
        }
        let (h, w) = (h.max(f), w.max(f));
        check_size(1, h, w, self.patch)?;
        Ok((h, w))
    }

    /// Frame size of a video of `frames` frames: `smart_resize` over the
    /// whole clip, each frame capped at `max_video_tokens` tokens (768) and
    /// a share of the budget (`cap_pixels_per_frame` of
    /// `Qwen3VLVideoProcessor`, the reference behavior).
    pub(crate) fn video_size(
        &self,
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<(usize, usize)> {
        let f = self.patch * self.merge;
        let frame_cap = product(&[768, f, f]);
        let per_frame = frame_cap
            .min((self.max_pixels / frames.max(1)) as u64)
            .max((self.min_pixels as f64 * 1.05) as u64);
        let max_pixels = per_frame.saturating_mul(frames as u64);
        let (mut hf, mut wf) = (height as f64, width as f64);
        if height < f || width < f {
            let scale = (f as f64 / hf).max(f as f64 / wf);
            hf = (hf * scale).floor();
            wf = (wf * scale).floor();
        }
        if hf.max(wf) / hf.min(wf) > 200.0 {
            return Err(webslm_core::Error::Media(format!(
                "a {width}x{height} video is too elongated (aspect ratio over 200)"
            ))
            .into());
        }
        let t = ((frames as f64 / self.temporal as f64).round_ties_even() as usize) * self.temporal;
        let mut h = ((hf / f as f64).round_ties_even() as usize) * f;
        let mut w = ((wf / f as f64).round_ties_even() as usize) * f;
        let n = frames as f64;
        if product(&[t, h, w]) > max_pixels {
            let beta = (n * hf * wf / max_pixels as f64).sqrt();
            h = ((hf / beta / f as f64).floor() as usize * f).max(f);
            w = ((wf / beta / f as f64).floor() as usize * f).max(f);
        } else if product(&[t, h, w]) < self.min_pixels as u64 {
            let beta = (self.min_pixels as f64 / (n * hf * wf)).sqrt();
            h = (hf * beta / f as f64).ceil() as usize * f;
            w = (wf * beta / f as f64).ceil() as usize * f;
        }
        let (h, w) = (h.max(f), w.max(f));
        check_size(1, h, w, self.patch)?;
        Ok((h, w))
    }

    /// Patches of `frames` (already resized, all the same size; padded to
    /// a multiple of the temporal patch with the last frame).
    pub(crate) fn patchify(&self, frames: &[Image]) -> QwenPatches {
        let (p, m, tp) = (self.patch, self.merge, self.temporal);
        let (h, w) = (frames[0].height() as usize, frames[0].width() as usize);
        let planes: Vec<Vec<f32>> = frames
            .iter()
            .map(|f| normalize(f, self.rescale, self.mean, self.std))
            .collect();
        let groups = frames.len().div_ceil(tp);
        let (gh, gw) = (h / p, w / p);
        let plane = h * w;
        let mut patches = Vec::with_capacity(groups * gh * gw * 3 * tp * p * p);
        for g in 0..groups {
            for hb in 0..gh / m {
                for wb in 0..gw / m {
                    for i in 0..m {
                        for j in 0..m {
                            let (r, c) = (hb * m + i, wb * m + j);
                            for ch in 0..3 {
                                for t in 0..tp {
                                    let frame = &planes[(g * tp + t).min(frames.len() - 1)];
                                    for ky in 0..p {
                                        let row =
                                            &frame[ch * plane + (r * p + ky) * w + c * p..][..p];
                                        patches.extend_from_slice(row);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        QwenPatches {
            patches,
            grid: [groups, gh, gw],
        }
    }
}

/// Refuses a processor that cuts patches of another shape than `loaded`, the
/// one the weights were checked against.
fn check_same_patches(processor: &QwenProcessor, loaded: &QwenProcessor) -> Result<()> {
    check_setting("patch_size", processor.patch, loaded.patch..=loaded.patch)?;
    check_setting(
        "temporal_patch_size",
        processor.temporal,
        loaded.temporal..=loaded.temporal,
    )?;
    check_setting("merge_size", processor.merge, loaded.merge..=loaded.merge)
}

/// The bilinear (`align_corners=True`) taps of a learned `side x side`
/// grid for row or column `index` of an axis of `size` patches: two
/// `(grid index, weight)` pairs.
fn taps(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let src = index as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
    let src = if size == 1 { 0.0 } else { src };
    let floor = src.floor();
    let lo = (floor as usize).min(side - 1);
    let hi = (floor as usize + 1).min(side - 1);
    let frac = src - floor;
    [(lo, 1.0 - frac), (hi, frac)]
}

/// The encoder, merger and processors of a Qwen3.5 checkpoint.
pub(crate) struct QwenVision<B: Backend> {
    patch_embed: Linear<B>,
    /// The learned position grid, `[side * side, hidden]` on the host.
    positions: Vec<f32>,
    side: usize,
    tower: VisionTower<B>,
    rope: Rope,
    merger_norm: LayerNorm<B>,
    merger_fc1: Linear<B>,
    merger_fc2: Linear<B>,
    pub(crate) image: QwenProcessor,
    pub(crate) video: QwenProcessor,
    /// The settings the processors were built from, for overrides.
    base: ProcessorConfig,
    video_base: Option<ProcessorConfig>,
    vision_config: serde_json::Value,
}

impl<B: Backend> QwenVision<B> {
    pub(crate) async fn load<S: WeightSource>(
        config: &ModelConfig,
        processor: &ProcessorConfig,
        video: Option<&ProcessorConfig>,
        loader: &Loader<'_, S, B>,
    ) -> Result<Self> {
        let vision = config
            .get("vision_config")
            .ok_or_else(|| ModelError::Weights("no vision_config".to_owned()))?;
        let heads = vision
            .get("num_heads")
            .and_then(serde_json::Value::as_u64)
            .map_or(12, clamped);
        let gelu = vision
            .get("hidden_act")
            .and_then(serde_json::Value::as_str)
            .and_then(Gelu::from_hidden_act)
            .unwrap_or(Gelu::Tanh);
        let theta = vision
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| vision.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(10_000.0);
        let prefix = "model.visual";
        let num_layers = (0..)
            .take_while(|i| loader.has(&format!("{prefix}.blocks.{i}.norm1.weight")))
            .count();
        let patch_embed =
            Linear::load_flattened(loader, &format!("{prefix}.patch_embed.proj")).await?;
        let pos_name = format!("{prefix}.pos_embed.weight");
        let positions = loader.checkpoint.read_f32(&pos_name).await?;
        let tower = VisionTower::load(
            loader,
            &TowerConfig {
                layers: &format!("{prefix}.blocks"),
                num_layers,
                names: &QWEN_NAMES,
                heads,
                eps: 1e-6,
                gelu,
                post_norm: None,
            },
        )
        .await?;
        let merger_norm = LayerNorm::load(loader, &format!("{prefix}.merger.norm"), 1e-6).await?;
        let merger_fc1 = Linear::load(loader, &format!("{prefix}.merger.linear_fc1")).await?;
        let merger_fc2 = Linear::load(loader, &format!("{prefix}.merger.linear_fc2")).await?;
        let image = QwenProcessor::from_config(processor, vision, false)?;
        let video_processor = QwenProcessor::from_config(video.unwrap_or(processor), vision, true)?;
        check_same_patches(&video_processor, &image)?;
        let hidden = tower.hidden();
        let side = position_grid(loader, &pos_name, hidden)?;
        if patch_embed.in_features() as u64
            != product(&[3, image.temporal, image.patch, image.patch])
            || patch_embed.out_features() != hidden
            || merger_fc1.in_features() as u64 != product(&[hidden, image.merge, image.merge])
            || merger_fc2.in_features() != merger_fc1.out_features()
        {
            return Err(ModelError::Weights(format!(
                "inconsistent Qwen vision shapes: patch embedding {}x{}, encoder width {hidden}, merger {}x{}",
                patch_embed.out_features(),
                patch_embed.in_features(),
                merger_fc1.out_features(),
                merger_fc1.in_features()
            )));
        }
        // Axial 2-D RoPE: the first quarter of each head's frequencies
        // turns with the row, the second with the column (rotate-half
        // over the whole head).
        let head_dim = tower.head_dim();
        if !head_dim.is_multiple_of(4) {
            return Err(ModelError::Weights(format!(
                "a 2-D rotary embedding over heads of {head_dim} dimensions (expected a multiple of 4)"
            )));
        }
        let quarter = head_dim / 4;
        let base: Vec<f32> = (0..quarter)
            .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / (head_dim / 2) as f32))
            .collect();
        let rope = Rope {
            head_dim,
            rotary_dim: head_dim,
            inv_freq: base.iter().chain(&base).copied().collect(),
            attention_scaling: 1.0,
            position_axes: std::iter::repeat_n(1, quarter)
                .chain(std::iter::repeat_n(2, quarter))
                .collect(),
        };
        Ok(Self {
            patch_embed,
            positions,
            side,
            tower,
            rope,
            merger_norm,
            merger_fc1,
            merger_fc2,
            image,
            video: video_processor,
            base: processor.clone(),
            video_base: video.cloned(),
            vision_config: vision.clone(),
        })
    }

    /// The image or video processor with `options` applied.
    fn processor_for(&self, options: &MediaOptions, for_video: bool) -> Result<QwenProcessor> {
        if options.overrides.is_empty() {
            return Ok(if for_video {
                self.video.clone()
            } else {
                self.image.clone()
            });
        }
        let base = if for_video {
            self.video_base.as_ref().unwrap_or(&self.base)
        } else {
            &self.base
        };
        let processor = QwenProcessor::from_config(
            &base.with_overrides(&options.overrides),
            &self.vision_config,
            for_video,
        )?;
        check_same_patches(&processor, &self.image)?;
        Ok(processor)
    }

    pub(crate) fn out_features(&self) -> usize {
        self.merger_fc2.out_features()
    }

    pub(crate) fn linears(&self) -> Vec<&Linear<B>> {
        let mut out = vec![&self.patch_embed, &self.merger_fc1, &self.merger_fc2];
        out.extend(self.tower.linears());
        out
    }

    /// Tokens of a patch grid: one per merge block.
    fn tokens(&self, grid: [usize; 3]) -> usize {
        grid[0] * grid[1] * grid[2] / (self.image.merge * self.image.merge)
    }

    /// The token grid `(t, h, w)` of a patch grid, for M-RoPE.
    fn token_grid(&self, grid: [usize; 3]) -> [usize; 3] {
        [1, grid[1] / self.image.merge, grid[2] / self.image.merge]
    }

    pub(crate) fn prepare_image(&self, image: &Image, options: &MediaOptions) -> Result<Prepared> {
        let p = &self.processor_for(options, false)?;
        let (h, w) = p.smart_size(image.height() as usize, image.width() as usize)?;
        let resized = resize(image, w as u32, h as u32, p.resample)?;
        let patches = p.patchify(&[resized]);
        let n = self.tokens(patches.grid);
        let grids = vec![self.token_grid(patches.grid)];
        Ok(Prepared {
            prompt: "<|image_pad|>".repeat(n),
            runs: vec![n],
            input: EncoderInput::Qwen(vec![patches]),
            grids,
        })
    }

    /// A video: frames sampled to the processor's rate (at most
    /// `max_frames`), resized together, each pair of frames one block of
    /// tokens after its timestamp.
    pub(crate) fn prepare_video(&self, video: &Video, options: &MediaOptions) -> Result<Prepared> {
        let p = &self.processor_for(options, true)?;
        let max_frames = options.max_frames.unwrap_or(p.max_frames).max(1);
        // `Qwen3VLVideoProcessor.sample_frames`: `int(duration * fps)`
        // frames within the bounds, evenly spread (indices rounded).
        let fps = options.fps.unwrap_or(p.fps);
        let n = video.frames.len();
        let wanted = ((video.length() * fps + 1e-9).floor() as usize)
            .max(p.min_frames)
            .min(max_frames)
            .min(n)
            .max(1);
        let video = video.subsample(wanted);
        let first = &video.frames[0];
        let frame_count = video.frames.len().max(p.temporal);
        let (h, w) = p.video_size(frame_count, first.height() as usize, first.width() as usize)?;
        let mut frames = Vec::with_capacity(video.frames.len());
        for frame in &video.frames {
            frames.push(resize(frame, w as u32, h as u32, p.resample)?);
        }
        let mut times = video.timestamps.clone();
        while !times.len().is_multiple_of(p.temporal) {
            times.push(*times.last().unwrap_or(&0.0));
            frames.push(frames[frames.len() - 1].clone());
        }
        let mut prompt = String::new();
        let mut runs = Vec::new();
        let mut grids = Vec::new();
        let mut groups = Vec::new();
        for (g, chunk) in frames.chunks(p.temporal).enumerate() {
            let patches = p.patchify(chunk);
            let n = self.tokens(patches.grid);
            let t = (times[g * p.temporal] + times[(g + 1) * p.temporal - 1]) / 2.0;
            prompt.push_str(&format!("<{t:.1} seconds><|vision_start|>"));
            prompt.push_str(&"<|video_pad|>".repeat(n));
            prompt.push_str("<|vision_end|>");
            runs.push(n);
            grids.push(self.token_grid(patches.grid));
            groups.push(patches);
        }
        Ok(Prepared {
            prompt,
            runs,
            input: EncoderInput::Qwen(groups),
            grids,
        })
    }

    /// Position embeddings of a patch grid in merge-block order: each
    /// patch's bilinear blend of the learned grid.
    fn position_embeddings(&self, grid: [usize; 3]) -> (Vec<f32>, Vec<u32>) {
        let [t, gh, gw] = grid;
        let m = self.image.merge;
        let hidden = self.tower.hidden();
        let per_frame = gh * gw;
        let mut pos = Vec::with_capacity(t * per_frame * hidden);
        let mut rope = vec![0u32; 3 * t * per_frame];
        let n = t * per_frame;
        let mut k = 0;
        for _ in 0..t {
            for hb in 0..gh / m {
                for wb in 0..gw / m {
                    for i in 0..m {
                        for j in 0..m {
                            let (r, c) = (hb * m + i, wb * m + j);
                            let mut acc = vec![0f32; hidden];
                            for (gr, wr) in taps(r, gh, self.side) {
                                for (gc, wc) in taps(c, gw, self.side) {
                                    let weight = wr * wc;
                                    let src =
                                        &self.positions[(gr * self.side + gc) * hidden..][..hidden];
                                    for (a, &v) in acc.iter_mut().zip(src) {
                                        *a += weight * v;
                                    }
                                }
                            }
                            pos.extend_from_slice(&acc);
                            rope[n + k] = r as u32;
                            rope[2 * n + k] = c as u32;
                            k += 1;
                        }
                    }
                }
            }
        }
        (pos, rope)
    }

    pub(crate) fn encode(&self, b: &B, input: &EncoderInput) -> Result<Vec<B::Tensor>> {
        let EncoderInput::Qwen(groups) = input else {
            return Err(ModelError::State("not a Qwen vision input".to_owned()));
        };
        let hidden = self.tower.hidden();
        let m2 = self.image.merge * self.image.merge;
        let mut outputs = Vec::with_capacity(groups.len());
        for group in groups {
            let [t, gh, gw] = group.grid;
            let n = t * gh * gw;
            let x = b
                .tensor(&group.patches, [n, self.patch_embed.in_features()])
                .map_err(backend)?;
            let x = self.patch_embed.forward(b, &x)?;
            let (pos, rope_positions) = self.position_embeddings(group.grid);
            let pos = b.tensor(&pos, [n, hidden]).map_err(backend)?;
            let x = b.add(&x, &pos).map_err(backend)?;
            let segments = vec![gh * gw; t];
            let y = self
                .tower
                .forward(b, &x, &segments, Some((&self.rope, &rope_positions)))?;
            let y = self.merger_norm.forward(b, &y)?;
            let y = b.reshape(&y, [n / m2, m2 * hidden]).map_err(backend)?;
            let y = self.merger_fc1.forward(b, &y)?;
            let y = b.gelu(&y, Gelu::Erf).map_err(backend)?;
            outputs.push(self.merger_fc2.forward(b, &y)?);
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor() -> QwenProcessor {
        QwenProcessor {
            patch: 16,
            temporal: 2,
            merge: 2,
            min_pixels: 65536,
            max_pixels: 16_777_216,
            resample: Resample::Bicubic,
            rescale: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
        }
    }

    #[test]
    fn smart_resize_rounds_to_blocks() {
        let p = processor();
        assert_eq!(p.smart_size(240, 320).unwrap(), (256, 320));
        // Below the minimum: scaled up.
        assert_eq!(p.smart_size(32, 32).unwrap(), (256, 256));
        assert!(p.smart_size(10, 3000).is_err());
    }

    #[test]
    fn patches_follow_merge_blocks() {
        let mut p = processor();
        p.patch = 1;
        p.rescale = 1.0;
        p.mean = [0.0; 3];
        p.std = [1.0; 3];
        // A 2x4 gray image whose values are their pixel index.
        let img = Image::from_gray(4, 2, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        let out = p.patchify(&[img]);
        assert_eq!(out.grid, [1, 2, 4]);
        // Per patch: 3 channels x 2 frames; the first value of each patch
        // is its pixel, in block order (0, 1, 4, 5), then (2, 3, 6, 7).
        let firsts: Vec<f32> = out.patches.chunks(6).map(|c| c[0]).collect();
        assert_eq!(firsts, [0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
    }

    #[test]
    fn taps_align_corners() {
        assert_eq!(taps(0, 4, 48), [(0, 1.0), (1, 0.0)]);
        let [(lo, wl), (hi, wh)] = taps(3, 4, 48);
        assert_eq!((lo, hi), (47, 47));
        assert!((wl + wh - 1.0).abs() < 1e-6);
        let [(lo, _), (hi, wh)] = taps(1, 3, 48);
        assert_eq!((lo, hi), (23, 24));
        assert!((wh - 0.5).abs() < 1e-6);
    }
}
