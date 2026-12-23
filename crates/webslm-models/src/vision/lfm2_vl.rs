//! LFM2-VL and LFM2.5-VL (`model_type: "lfm2_vl"`): a SigLIP2 NaFlex
//! encoder (images at their own aspect ratio, the learned position grid
//! resized to each image), a pixel unshuffle and a two-layer GELU
//! projector into the language model.
//!
//! The processor follows `transformers`' `Lfm2VlImageProcessor` and
//! `Lfm2VlProcessor`: an image small enough is resized so that its sides
//! are multiples of 32 within `min_image_tokens..=max_image_tokens`
//! tokens; a larger one is cut into a grid of 512-pixel tiles (between
//! `min_tiles` and `max_tiles`, the grid closest to its aspect ratio) and a
//! thumbnail of the whole image is added. The prompt wraps the tokens in
//! `<|image_start|>` and `<|image_end|>`, naming each tile
//! (`<|img_row_i_col_j|>`) and the thumbnail (`<|img_thumbnail|>`).
//!
//! As for Idefics3, the encoder sees the patches in the order of the
//! unshuffle blocks, so the unshuffle is a reshape of its output.

use webslm_core::size::{clamped, product};
use webslm_core::vision::{Image, Resample, resize};
use webslm_core::{ModelConfig, ProcessorConfig, WeightSource};
use webslm_ops::{Backend, Gelu};

use super::tower::{SIGLIP_NAMES, TowerConfig, VisionTower};
use super::{
    EncoderInput, GROUPS, MAX_IMAGE_TOKENS, MediaOptions, Norm, PATCHES, Prepared, check_norm,
    check_setting, check_size, position_grid,
};
use crate::blocks::{LayerNorm, Linear, Loader};
use crate::error::{ModelError, Result, backend};

/// Most tiles of one image (the released checkpoints ask for 10).
const MAX_TILES: usize = 128;

/// The processor's settings.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Lfm2VlProcessor {
    pub downsample: usize,
    pub patch: usize,
    pub tile: usize,
    pub do_image_splitting: bool,
    pub min_tiles: usize,
    pub max_tiles: usize,
    pub use_thumbnail: bool,
    pub min_image_tokens: usize,
    pub max_image_tokens: usize,
    pub max_pixels_tolerance: f64,
    pub use_image_special_tokens: bool,
    pub resample: Resample,
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Python's `round` (half to even) of `number / factor`, times `factor`.
fn round_by_factor(number: usize, factor: usize) -> usize {
    ((number as f64 / factor as f64).round_ties_even() as usize) * factor
}

/// What [`Lfm2VlProcessor::tiles`] cuts an image into: the tiles, the grid
/// `(rows, cols)` and the smart-resized `(height, width)`.
type Tiles = (Vec<Image>, usize, usize, (usize, usize));

impl Lfm2VlProcessor {
    pub(crate) fn from_config(config: &ProcessorConfig, model: &ModelConfig) -> Result<Self> {
        // The model config repeats most settings; the processor's win.
        let get = |key: &str| {
            config.usize(key).or_else(|| {
                model
                    .get(key)
                    .and_then(serde_json::Value::as_u64)
                    .map(clamped)
            })
        };
        let flag = |key: &str, default: bool| {
            config
                .get(key)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or_else(|| {
                    model
                        .get(key)
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(default)
                })
        };
        let (mean, std) = config.normalization([0.5; 3], [0.5; 3]);
        let processor = Self {
            downsample: get("downsample_factor").unwrap_or(2),
            patch: get("encoder_patch_size").unwrap_or(16),
            tile: get("tile_size").unwrap_or(512),
            do_image_splitting: flag("do_image_splitting", true),
            min_tiles: get("min_tiles").unwrap_or(2),
            max_tiles: get("max_tiles").unwrap_or(10),
            use_thumbnail: flag("use_thumbnail", true),
            min_image_tokens: get("min_image_tokens").unwrap_or(64),
            max_image_tokens: get("max_image_tokens").unwrap_or(256),
            max_pixels_tolerance: config
                .f64("max_pixels_tolerance")
                .or_else(|| {
                    model
                        .get("max_pixels_tolerance")
                        .and_then(serde_json::Value::as_f64)
                })
                .unwrap_or(2.0),
            use_image_special_tokens: flag("use_image_special_tokens", true),
            resample: config.resample(Resample::Bilinear),
            rescale: config.rescale(),
            mean,
            std,
        };
        processor.check()?;
        Ok(processor)
    }

    /// Refuses settings no image can be prepared with.
    fn check(&self) -> Result<()> {
        check_setting("downsample_factor", self.downsample, GROUPS)?;
        check_setting("encoder_patch_size", self.patch, PATCHES)?;
        check_setting("tile_size", self.tile, self.patch * self.downsample..=8192)?;
        check_setting("min_tiles", self.min_tiles, 0..=MAX_TILES)?;
        check_setting("max_tiles", self.max_tiles, 1..=MAX_TILES)?;
        check_setting(
            "min_image_tokens",
            self.min_image_tokens,
            0..=MAX_IMAGE_TOKENS,
        )?;
        check_setting(
            "max_image_tokens",
            self.max_image_tokens,
            1..=MAX_IMAGE_TOKENS,
        )?;
        check_norm(&self.norm())
    }

    /// Pixels of an image of `tokens` tokens.
    fn pixels(&self, tokens: usize) -> u64 {
        let f = self.patch * self.downsample;
        product(&[tokens, f, f])
    }

    fn norm(&self) -> Norm {
        Norm {
            rescale: self.rescale,
            mean: self.mean,
            std: self.std,
        }
    }

    fn is_too_large(&self, height: usize, width: usize) -> bool {
        let f = self.patch * self.downsample;
        let h = round_by_factor(height, f).max(self.patch);
        let w = round_by_factor(width, f).max(self.patch);
        product(&[h, w]) as f64
            > self.pixels(self.max_image_tokens) as f64 * self.max_pixels_tolerance
    }

    /// `(height, width)` with sides multiple of `patch * downsample` and
    /// a token count within bounds (`smart_resize`).
    pub(crate) fn smart_size(&self, height: usize, width: usize) -> (usize, usize) {
        let f = self.patch * self.downsample;
        let (min_pixels, max_pixels) = (
            self.pixels(self.min_image_tokens),
            self.pixels(self.max_image_tokens),
        );
        let mut h = round_by_factor(height, f).max(f);
        let mut w = round_by_factor(width, f).max(f);
        let (hf, wf) = (height as f64, width as f64);
        if product(&[h, w]) > max_pixels {
            let beta = (hf * wf / max_pixels as f64).sqrt();
            h = ((hf / beta / f as f64).floor() as usize * f).max(f);
            w = ((wf / beta / f as f64).floor() as usize * f).max(f);
        } else if product(&[h, w]) < min_pixels {
            let beta = (min_pixels as f64 / (hf * wf)).sqrt();
            h = (hf * beta / f as f64).ceil() as usize * f;
            w = (wf * beta / f as f64).ceil() as usize * f;
        }
        (h, w)
    }

    /// The tile grid `(columns, rows)` closest to the image's aspect ratio.
    pub(crate) fn grid(&self, height: usize, width: usize) -> (usize, usize) {
        let mut ratios: Vec<(usize, usize)> = Vec::new();
        for n in self.min_tiles..=self.max_tiles {
            for w in 1..=n {
                for h in 1..=n {
                    if (self.min_tiles..=self.max_tiles).contains(&(w * h))
                        && !ratios.contains(&(w, h))
                    {
                        ratios.push((w, h));
                    }
                }
            }
        }
        ratios.sort_by_key(|&(w, h)| w * h);
        let aspect = width as f64 / height as f64;
        let area = product(&[width, height]) as f64;
        let mut best = (1, 1);
        let mut best_diff = f64::INFINITY;
        for (w, h) in ratios {
            let diff = (aspect - w as f64 / h as f64).abs();
            if diff < best_diff {
                best_diff = diff;
                best = (w, h);
            } else if diff == best_diff {
                let target = product(&[self.tile, self.tile, w, h]) as f64;
                if area > 0.5 * target {
                    best = (w, h);
                }
            }
        }
        best
    }

    /// The tiles (row by row, then the thumbnail) or the single resized
    /// image, the grid `(rows, cols)` and the smart-resized size.
    pub(crate) fn tiles(&self, image: &Image) -> Result<Tiles> {
        let (height, width) = (image.height() as usize, image.width() as usize);
        let splitting = self.do_image_splitting && !(self.min_tiles == 1 && self.max_tiles == 1);
        let (new_h, new_w) = self.smart_size(height, width);
        if splitting && self.is_too_large(height, width) {
            let (cols, rows) = self.grid(height, width);
            let t = self.tile;
            check_size(rows * cols, t, t, self.patch)?;
            let resized = resize(image, (t * cols) as u32, (t * rows) as u32, self.resample)?;
            let mut tiles = Vec::with_capacity(rows * cols + 1);
            for r in 0..rows {
                for c in 0..cols {
                    tiles.push(resized.crop((c * t) as u32, (r * t) as u32, t as u32, t as u32)?);
                }
            }
            if self.use_thumbnail && rows * cols != 1 {
                check_size(1, new_h, new_w, self.patch)?;
                tiles.push(resize(image, new_w as u32, new_h as u32, self.resample)?);
            }
            // A single tile stands for the image: its tokens are the tile's.
            let whole = if rows * cols == 1 {
                (t, t)
            } else {
                (new_h, new_w)
            };
            return Ok((tiles, rows, cols, whole));
        }
        check_size(1, new_h, new_w, self.patch)?;
        let single = resize(image, new_w as u32, new_h as u32, self.resample)?;
        Ok((vec![single], 1, 1, (new_h, new_w)))
    }

    /// Tokens the encoder makes of an image of `height x width` pixels: whole
    /// unshuffle blocks only, as [`Lfm2Vl::patchify`] cuts them.
    fn tokens(&self, height: usize, width: usize) -> usize {
        (height / self.patch / self.downsample) * (width / self.patch / self.downsample)
    }

    /// The text replacing `<image>` and the tokens of each run.
    pub(crate) fn prompt(
        &self,
        rows: usize,
        cols: usize,
        size: (usize, usize),
    ) -> (String, Vec<usize>) {
        let image = "<image>";
        let per_tile = self.tokens(self.tile, self.tile);
        let whole = self.tokens(size.0, size.1);
        let special = self.use_image_special_tokens;
        let mut out = String::new();
        let mut runs = Vec::new();
        if special {
            out.push_str("<|image_start|>");
        }
        if rows > 1 || cols > 1 {
            for r in 0..rows {
                for c in 0..cols {
                    if special {
                        out.push_str(&format!("<|img_row_{}_col_{}|>", r + 1, c + 1));
                    }
                    out.push_str(&image.repeat(per_tile));
                    runs.push(per_tile);
                }
            }
            if self.use_thumbnail {
                if special {
                    out.push_str("<|img_thumbnail|>");
                }
                out.push_str(&image.repeat(whole));
                runs.push(whole);
            }
        } else {
            out.push_str(&image.repeat(whole));
            runs.push(whole);
        }
        if special {
            out.push_str("<|image_end|>");
        }
        // Without separators, runs that touch are one run of tokens.
        if !special {
            runs = vec![runs.iter().sum()];
        }
        (out, runs)
    }
}

/// The weights of SigLIP2's position-embedding resize along one axis:
/// `F.interpolate(mode="bilinear", align_corners=False, antialias=True)`
/// from `grid` to `size` positions, computed in f32 like `transformers`
/// (`Siglip2VisionEmbeddings.resize_positional_embeddings`).
fn axis_weights(grid: usize, size: usize) -> Vec<Vec<f32>> {
    let scale = grid as f32 / size as f32;
    let support = scale.max(1.0);
    (0..size)
        .map(|i| {
            let center = (i as f32 + 0.5) * scale - 0.5;
            let mut w: Vec<f32> = (0..grid)
                .map(|s| (1.0 - (s as f32 - center).abs() / support).max(0.0))
                .collect();
            let total: f32 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= total);
            w
        })
        .collect()
}

/// The encoder, the projector and the processor of an LFM2-VL model.
pub(crate) struct Lfm2Vl<B: Backend> {
    patch_embed: Linear<B>,
    /// The learned position grid, `[grid * grid, hidden]` on the host
    /// (resized for every image).
    positions: Vec<f32>,
    grid: usize,
    tower: VisionTower<B>,
    norm: Option<LayerNorm<B>>,
    linear_1: Linear<B>,
    gelu: Gelu,
    linear_2: Linear<B>,
    pub(crate) processor: Lfm2VlProcessor,
    /// The settings the processor was built from, for overrides.
    base: ProcessorConfig,
    model_config: ModelConfig,
}

impl<B: Backend> Lfm2Vl<B> {
    pub(crate) async fn load<S: WeightSource>(
        config: &ModelConfig,
        processor: &ProcessorConfig,
        loader: &Loader<'_, S, B>,
    ) -> Result<Self> {
        let vision = config
            .get("vision_config")
            .ok_or_else(|| ModelError::Weights("no vision_config".to_owned()))?;
        let heads = vision
            .get("num_attention_heads")
            .and_then(serde_json::Value::as_u64)
            .map_or(12, clamped);
        let eps = vision
            .get("layer_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-6);
        let gelu = vision
            .get("hidden_act")
            .and_then(serde_json::Value::as_str)
            .and_then(Gelu::from_hidden_act)
            .unwrap_or(Gelu::Tanh);
        let prefix =
            if loader.has("model.vision_tower.vision_model.embeddings.patch_embedding.weight") {
                "model.vision_tower.vision_model"
            } else {
                "model.vision_tower"
            };
        let num_layers = (0..)
            .take_while(|i| loader.has(&format!("{prefix}.encoder.layers.{i}.layer_norm1.weight")))
            .count();
        let patch_embed =
            Linear::load_flattened(loader, &format!("{prefix}.embeddings.patch_embedding")).await?;
        let pos_name = format!("{prefix}.embeddings.position_embedding.weight");
        let positions = loader.checkpoint.read_f32(&pos_name).await?;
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
        let projector = "model.multi_modal_projector";
        let norm = if loader.has(&format!("{projector}.layer_norm.weight")) {
            Some(LayerNorm::load(loader, &format!("{projector}.layer_norm"), 1e-5).await?)
        } else {
            None
        };
        let linear_1 = Linear::load(loader, &format!("{projector}.linear_1")).await?;
        let linear_2 = Linear::load(loader, &format!("{projector}.linear_2")).await?;
        let projector_gelu = config
            .get("projector_hidden_act")
            .and_then(serde_json::Value::as_str)
            .and_then(Gelu::from_hidden_act)
            .unwrap_or(Gelu::Erf);
        let base = processor.clone();
        let processor = Lfm2VlProcessor::from_config(processor, config)?;
        let hidden = tower.hidden();
        let grid = position_grid(loader, &pos_name, hidden)?;
        let f = processor.downsample;
        if patch_embed.in_features() != 3 * processor.patch * processor.patch
            || patch_embed.out_features() != hidden
            || linear_1.in_features() as u64 != product(&[hidden, f, f])
            || linear_2.in_features() != linear_1.out_features()
        {
            return Err(ModelError::Weights(format!(
                "inconsistent LFM2-VL shapes: patch embedding {}x{}, encoder width {hidden}, projector {}x{}",
                patch_embed.out_features(),
                patch_embed.in_features(),
                linear_1.out_features(),
                linear_1.in_features()
            )));
        }
        Ok(Self {
            patch_embed,
            positions,
            grid,
            tower,
            norm,
            linear_1,
            gelu: projector_gelu,
            linear_2,
            processor,
            base,
            model_config: config.clone(),
        })
    }

    pub(crate) fn out_features(&self) -> usize {
        self.linear_2.out_features()
    }

    pub(crate) fn linears(&self) -> Vec<&Linear<B>> {
        let mut out = vec![&self.patch_embed, &self.linear_1, &self.linear_2];
        out.extend(self.tower.linears());
        out
    }

    pub(crate) fn prepare_image(&self, image: &Image, options: &MediaOptions) -> Result<Prepared> {
        let p = if options.overrides.is_empty() {
            self.processor.clone()
        } else {
            let p = Lfm2VlProcessor::from_config(
                &self.base.with_overrides(&options.overrides),
                &self.model_config,
            )?;
            // The weights fix these two.
            check_setting(
                "encoder_patch_size",
                p.patch,
                self.processor.patch..=self.processor.patch,
            )?;
            check_setting(
                "downsample_factor",
                p.downsample,
                self.processor.downsample..=self.processor.downsample,
            )?;
            p
        };
        let (tiles, rows, cols, size) = p.tiles(image)?;
        let (prompt, runs) = p.prompt(rows, cols, size);
        Ok(Prepared {
            prompt,
            runs,
            input: EncoderInput::Tiles(tiles, p.norm()),
            grids: Vec::new(),
        })
    }

    /// Patches of one image in unshuffle block order, flattened as
    /// `(y, x, channel)` (SigLIP2's linear patch embedding), with their
    /// resized position embeddings in the same order. Odd patch rows or
    /// columns (a side not a multiple of the block) are dropped, as the
    /// unshuffle of `transformers` drops them.
    fn patchify(&self, image: &Image, norm: &Norm) -> (Vec<f32>, Vec<f32>, usize) {
        let p = self.processor.patch;
        let f = self.processor.downsample;
        let (h, w) = (image.height() as usize, image.width() as usize);
        let (gh, gw) = (h / p, w / p);
        let pixels = norm.apply(image);
        let plane = h * w;
        let hidden = self.tower.hidden();
        let rows_w = axis_weights(self.grid, gh);
        let cols_w = axis_weights(self.grid, gw);
        let (bh, bw) = (gh / f, gw / f);
        let n = bh * bw * f * f;
        let mut patches = Vec::with_capacity(n * 3 * p * p);
        let mut pos = Vec::with_capacity(n * hidden);
        let mut row_mix = vec![0f32; self.grid * hidden];
        for tr in 0..bh {
            for tc in 0..bw {
                for i in 0..f {
                    for j in 0..f {
                        let (r, c) = (tr * f + i, tc * f + j);
                        for ky in 0..p {
                            for kx in 0..p {
                                let at = (r * p + ky) * w + c * p + kx;
                                for ch in 0..3 {
                                    patches.push(pixels[ch * plane + at]);
                                }
                            }
                        }
                        // Weighted rows of the grid, then columns.
                        row_mix.iter_mut().for_each(|v| *v = 0.0);
                        for (gr, &wr) in rows_w[r].iter().enumerate() {
                            if wr == 0.0 {
                                continue;
                            }
                            for (gc, &wc) in cols_w[c].iter().enumerate() {
                                let weight = wr * wc;
                                if weight == 0.0 {
                                    continue;
                                }
                                let src =
                                    &self.positions[(gr * self.grid + gc) * hidden..][..hidden];
                                for (acc, &v) in row_mix[..hidden].iter_mut().zip(src) {
                                    *acc += weight * v;
                                }
                            }
                        }
                        pos.extend_from_slice(&row_mix[..hidden]);
                    }
                }
            }
        }
        (patches, pos, n)
    }

    pub(crate) fn encode(&self, b: &B, input: &EncoderInput) -> Result<Vec<B::Tensor>> {
        let EncoderInput::Tiles(tiles, norm) = input else {
            return Err(ModelError::State("not an LFM2-VL input".to_owned()));
        };
        let hidden = self.tower.hidden();
        let f2 = self.processor.downsample * self.processor.downsample;
        let mut outputs = Vec::with_capacity(tiles.len());
        for tile in tiles {
            let (patches, pos, n) = self.patchify(tile, norm);
            let x = b
                .tensor(&patches, [n, self.patch_embed.in_features()])
                .map_err(backend)?;
            let x = self.patch_embed.forward(b, &x)?;
            let pos = b.tensor(&pos, [n, hidden]).map_err(backend)?;
            let x = b.add(&x, &pos).map_err(backend)?;
            let y = self.tower.forward(b, &x, &[n], None)?;
            let mut z = b.reshape(&y, [n / f2, f2 * hidden]).map_err(backend)?;
            if let Some(norm) = &self.norm {
                z = norm.forward(b, &z)?;
            }
            let z = self.linear_1.forward(b, &z)?;
            let z = b.gelu(&z, self.gelu).map_err(backend)?;
            outputs.push(self.linear_2.forward(b, &z)?);
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor() -> Lfm2VlProcessor {
        Lfm2VlProcessor {
            downsample: 2,
            patch: 16,
            tile: 512,
            do_image_splitting: true,
            min_tiles: 2,
            max_tiles: 10,
            use_thumbnail: true,
            min_image_tokens: 64,
            max_image_tokens: 256,
            max_pixels_tolerance: 2.0,
            use_image_special_tokens: true,
            resample: Resample::Bilinear,
            rescale: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    #[test]
    fn sizes_and_grids_follow_the_processor() {
        let p = processor();
        // 320x240: rounded to multiples of 32 (7.5 rounds to even 8).
        assert_eq!(p.smart_size(240, 320), (256, 320));
        assert!(!p.is_too_large(240, 320));
        // Tiny images are scaled up to 64 tokens.
        assert_eq!(p.smart_size(32, 32), (256, 256));
        assert!(p.is_too_large(1024, 1536));
        assert_eq!(p.grid(1024, 1536), (3, 2));
        assert_eq!(p.grid(2000, 500), (1, 4));
        assert_eq!(round_by_factor(48, 32), 64);
        assert_eq!(round_by_factor(16, 32), 0);
    }

    #[test]
    fn prompts_wrap_tiles_and_thumbnail() {
        let p = processor();
        let (single, runs) = p.prompt(1, 1, (256, 320));
        assert_eq!(runs, [80]);
        assert!(
            single.starts_with("<|image_start|><image>")
                && single.ends_with("<image><|image_end|>")
        );
        let (split, runs) = p.prompt(2, 3, (384, 576));
        assert_eq!(runs, [256, 256, 256, 256, 256, 256, 216]);
        assert!(split.contains("<|img_row_2_col_3|><image>"));
        assert!(split.contains("<|img_thumbnail|><image>"));
    }

    #[test]
    fn position_weights_interpolate() {
        // Same size: the identity.
        let w = axis_weights(4, 4);
        assert_eq!(w[2], [0.0, 0.0, 1.0, 0.0]);
        // Downscaling by 2 averages pairs.
        let w = axis_weights(4, 2);
        assert!((w[0][0] - w[0][1]).abs() < 1e-6 && w[0][3] < w[0][1]);
        for row in axis_weights(16, 9) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }
}
