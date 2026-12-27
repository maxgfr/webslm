//! Images and videos for vision-language models, as the host hands them
//! over: decoded pixels (the browser decodes with `createImageBitmap`), or
//! PNG, JPEG, WebP and GIF files decoded here with the `decode` feature
//! (the command-line tool and the Node addon).
//!
//! - [`Image`]: 8-bit RGB pixels, built from RGBA, RGB or gray buffers;
//! - [`Video`]: frames already sampled by the host, with their timestamps;
//! - [`resize`]: Pillow's convolution resampling (`Image.resize` with
//!   `NEAREST`, `BOX`, `BILINEAR`, `HAMMING`, `BICUBIC` or `LANCZOS`), on
//!   8-bit values with Pillow's fixed-point coefficients, so that images
//!   preprocessed here match the `transformers` image processors that
//!   resize with Pillow;
//! - [`normalize`]: rescale and normalize into channel-first f32 values;
//! - [`ProcessorConfig`]: `preprocessor_config.json` and
//!   `processor_config.json`.
//!
//! The processors of each model family (tiling, patching, prompt
//! expansion) live with the vision encoders in `webslm-models`.

// The resampling follows Pillow's `libImaging/Resample.c`, and the
// transparency compositing its `libImaging/AlphaComposite.c` (MIT-CMU
// license), see THIRD_PARTY.md.

use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::size::product;

/// An 8-bit RGB image, row-major, three bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

fn media_error(reason: impl Into<String>) -> Error {
    Error::Media(reason.into())
}

impl Image {
    /// An image from `width * height * 3` RGB bytes.
    pub fn from_rgb(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self> {
        let expected = product(&[width as usize, height as usize, 3]);
        if width == 0 || height == 0 || rgb.len() as u64 != expected {
            return Err(media_error(format!(
                "{} RGB bytes for a {width}x{height} image (expected {expected})",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }

    /// An image from `width * height * 4` RGBA bytes (what a canvas or
    /// `createImageBitmap` gives, not premultiplied). Transparent pixels
    /// are composited on white, like the processors' `convert_to_rgb`
    /// (Pillow's `alpha_composite`, to the same rounding).
    pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Self> {
        let expected = product(&[width as usize, height as usize, 4]);
        if rgba.len() as u64 != expected {
            return Err(media_error(format!(
                "{} RGBA bytes for a {width}x{height} image (expected {expected})",
                rgba.len()
            )));
        }
        let rgb = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| {
                let a = u32::from(p[3]);
                let over_white = |c: u8| -> u8 {
                    if a == 255 {
                        return c;
                    }
                    // `AlphaComposite.c` with an opaque white destination:
                    // 7 bits of precision, division by 255 by shifts.
                    let t = ((u32::from(c) * a + 255 * (255 - a)) << 7) + (0x80 << 7);
                    ((((t >> 8) + t) >> 8) >> 7) as u8
                };
                [over_white(p[0]), over_white(p[1]), over_white(p[2])]
            })
            .collect();
        Self::from_rgb(width, height, rgb)
    }

    /// Decodes a PNG, JPEG, WebP or GIF file (the first frame of an
    /// animation), with the `decode` feature.
    #[cfg(feature = "decode")]
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let image = image::load_from_memory(bytes)
            .map_err(|e| media_error(format!("cannot decode the image: {e}")))?;
        if image.color().has_alpha() {
            let rgba = image.to_rgba8();
            Self::from_rgba(rgba.width(), rgba.height(), rgba.as_raw())
        } else {
            let rgb = image.to_rgb8();
            Self::from_rgb(rgb.width(), rgb.height(), rgb.into_raw())
        }
    }

    /// The width and height of a file [`Image::decode`] takes, read from its
    /// header: the pixels are not decoded.
    #[cfg(feature = "decode")]
    pub fn read_size(bytes: &[u8]) -> Result<(u32, u32)> {
        image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(image::ImageError::from)
            .and_then(image::ImageReader::into_dimensions)
            .map_err(|e| media_error(format!("cannot decode the image: {e}")))
    }

    /// An image from `width * height` gray bytes.
    pub fn from_gray(width: u32, height: u32, gray: &[u8]) -> Result<Self> {
        let rgb = gray.iter().flat_map(|&g| [g, g, g]).collect();
        Self::from_rgb(width, height, rgb)
    }

    /// An image from `width * height * channels` bytes, `channels` being
    /// 1 (gray), 3 (RGB) or 4 (RGBA).
    pub fn from_pixels(width: u32, height: u32, channels: u32, data: &[u8]) -> Result<Self> {
        match channels {
            1 => Self::from_gray(width, height, data),
            3 => Self::from_rgb(width, height, data.to_vec()),
            4 => Self::from_rgba(width, height, data),
            other => Err(media_error(format!(
                "{other} channels per pixel (expected 1, 3 or 4)"
            ))),
        }
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The RGB bytes, row-major.
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }

    /// The `width x height` region whose top-left corner is `(x, y)`.
    pub fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> Result<Self> {
        let inside =
            |start: u32, len: u32, size: u32| start.checked_add(len).is_some_and(|end| end <= size);
        if !inside(x, width, self.width) || !inside(y, height, self.height) {
            return Err(media_error(format!(
                "crop {width}x{height} at ({x}, {y}) of a {}x{} image",
                self.width, self.height
            )));
        }
        let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
        let stride = self.width as usize * 3;
        for row in y..y + height {
            let start = row as usize * stride + x as usize * 3;
            rgb.extend_from_slice(&self.rgb[start..start + width as usize * 3]);
        }
        Self::from_rgb(width, height, rgb)
    }

    /// A 64-bit fingerprint of the pixels (FNV-1a over the size and the
    /// bytes), which tells cached image tokens apart.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = Fnv::new();
        hash.write(&self.width.to_le_bytes());
        hash.write(&self.height.to_le_bytes());
        hash.write(&self.rgb);
        hash.finish()
    }
}

/// FNV-1a, 64 bits.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Frames of a video, sampled by the host (the browser seeks a `<video>`
/// element, the command-line tool runs `ffmpeg`), with the time of each.
#[derive(Debug, Clone, PartialEq)]
pub struct Video {
    /// The frames, in order; all the same size.
    pub frames: Vec<Image>,
    /// Time of each frame in seconds from the start of the video.
    pub timestamps: Vec<f64>,
    /// Length of the whole video in seconds, when known.
    pub duration: Option<f64>,
}

impl Video {
    /// A video from frames taken every `1 / fps` seconds from the start.
    pub fn from_frames(frames: Vec<Image>, fps: f64) -> Result<Self> {
        if fps.is_nan() || fps <= 0.0 {
            return Err(media_error(format!("frame rate {fps}")));
        }
        let timestamps = (0..frames.len()).map(|i| i as f64 / fps).collect();
        let duration = Some(frames.len() as f64 / fps);
        Self::new(frames, timestamps, duration)
    }

    /// A video from frames and the time of each.
    pub fn new(frames: Vec<Image>, timestamps: Vec<f64>, duration: Option<f64>) -> Result<Self> {
        if frames.is_empty() {
            return Err(media_error("a video needs at least one frame"));
        }
        if timestamps.len() != frames.len() {
            return Err(media_error(format!(
                "{} timestamps for {} frames",
                timestamps.len(),
                frames.len()
            )));
        }
        let (w, h) = (frames[0].width, frames[0].height);
        if frames.iter().any(|f| f.width != w || f.height != h) {
            return Err(media_error("video frames differ in size"));
        }
        Ok(Self {
            frames,
            timestamps,
            duration,
        })
    }

    /// Length in seconds: the given duration, else the last timestamp.
    pub fn length(&self) -> f64 {
        self.duration
            .unwrap_or_else(|| self.timestamps.last().copied().unwrap_or(0.0))
    }

    /// Fingerprint of every frame and timestamp.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = Fnv::new();
        for (frame, t) in self.frames.iter().zip(&self.timestamps) {
            hash.write(&frame.fingerprint().to_le_bytes());
            hash.write(&t.to_le_bytes());
        }
        hash.finish()
    }

    /// Keeps at most `max_frames` frames, evenly spread over the video
    /// (the first and last kept): `np.linspace(0, n - 1, max_frames)`
    /// rounded, like Qwen's video processors.
    pub fn subsample(&self, max_frames: usize) -> Self {
        let n = self.frames.len();
        if max_frames == 0 || n <= max_frames {
            return self.clone();
        }
        self.select(&linspace_indices(0, n - 1, max_frames, true))
    }

    /// The frames at `indices` (ascending; repeats are dropped).
    pub fn select(&self, indices: &[usize]) -> Self {
        let mut picks: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| i < self.frames.len())
            .collect();
        picks.dedup();
        if picks.is_empty() {
            picks.push(0);
        }
        Self {
            frames: picks.iter().map(|&i| self.frames[i].clone()).collect(),
            timestamps: picks.iter().map(|&i| self.timestamps[i]).collect(),
            duration: self.duration,
        }
    }

    /// The frames to keep at `fps` frames per second of video, at most
    /// `max_frames` (at least one): [`Video::subsample`] to that count.
    pub fn sample(&self, fps: f64, max_frames: usize) -> Self {
        let wanted = (self.length() * fps).round().max(1.0) as usize;
        self.subsample(wanted.min(max_frames.max(1)))
    }
}

/// `count` indices evenly spread over `start..=end` as
/// `np.linspace(start, end, count)` computes them, then rounded (half to
/// even, `.round()`) or truncated (`dtype=int`).
pub fn linspace_indices(start: usize, end: usize, count: usize, round: bool) -> Vec<usize> {
    match count {
        0 => Vec::new(),
        1 => vec![start],
        _ => {
            let step = (end as f64 - start as f64) / (count - 1) as f64;
            (0..count)
                .map(|i| {
                    let v = if i == count - 1 {
                        end as f64
                    } else {
                        i as f64 * step + start as f64
                    };
                    (if round {
                        v.round_ties_even()
                    } else {
                        v.floor()
                    }) as usize
                })
                .collect()
        }
    }
}

/// An image or a video of a chat message.
#[derive(Debug, Clone, PartialEq)]
pub enum Media {
    /// One image.
    Image(Image),
    /// Sampled video frames.
    Video(Video),
}

impl Media {
    /// Fingerprint of the content.
    pub fn fingerprint(&self) -> u64 {
        match self {
            Self::Image(image) => image.fingerprint(),
            Self::Video(video) => video.fingerprint() ^ 0x5649_4445_4f00_0000,
        }
    }
}

/// Pillow's resampling filters, with the numbers of `PIL.Image.Resampling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resample {
    /// `0`.
    Nearest,
    /// `1`: windowed sinc over 3 lobes.
    Lanczos,
    /// `2`: triangle filter.
    Bilinear,
    /// `3`: cubic convolution with `a = -0.5`.
    Bicubic,
    /// `4`: box filter.
    Box,
    /// `5`: Hamming-windowed sinc over 1 lobe.
    Hamming,
}

impl Resample {
    /// The filter with Pillow's number (`resample` in processor configs).
    pub fn from_pil(code: u64) -> Option<Self> {
        Some(match code {
            0 => Self::Nearest,
            1 => Self::Lanczos,
            2 => Self::Bilinear,
            3 => Self::Bicubic,
            4 => Self::Box,
            5 => Self::Hamming,
            _ => return None,
        })
    }

    /// Half-width of the filter at scale 1.
    fn support(self) -> f64 {
        match self {
            Self::Nearest | Self::Box => 0.5,
            Self::Bilinear | Self::Hamming => 1.0,
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        fn sinc(x: f64) -> f64 {
            if x == 0.0 {
                1.0
            } else {
                let x = x * std::f64::consts::PI;
                x.sin() / x
            }
        }
        match self {
            Self::Nearest | Self::Box => {
                if (-0.5..0.5).contains(&x) {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Bilinear => {
                let x = x.abs();
                if x < 1.0 { 1.0 - x } else { 0.0 }
            }
            Self::Hamming => {
                let x = x.abs();
                if x == 0.0 {
                    1.0
                } else if x >= 1.0 {
                    0.0
                } else {
                    let x = x * std::f64::consts::PI;
                    x.sin() / x * (0.54 + 0.46 * x.cos())
                }
            }
            Self::Bicubic => {
                const A: f64 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            Self::Lanczos => {
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// Fixed-point precision of Pillow's 8-bit coefficients.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Per output pixel: the first input pixel and the number of taps, and
/// the fixed-point coefficients (`ksize` per output; Pillow's
/// `precompute_coeffs` and `normalize_coeffs_8bpc`).
struct Coefficients {
    bounds: Vec<(usize, usize)>,
    ksize: usize,
    kk: Vec<i32>,
}

fn precompute(in_size: usize, out_size: usize, filter: Resample) -> Coefficients {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C casts truncate towards zero; negative values clamp to 0 anyway.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let count = xmax.saturating_sub(xmin);
        let mut ww = 0.0;
        for (x, w) in k.iter_mut().enumerate().take(count) {
            *w = filter.weight((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *w;
        }
        for (x, slot) in kk[xx * ksize..(xx + 1) * ksize].iter_mut().enumerate() {
            let w = if x < count && ww != 0.0 {
                k[x] / ww
            } else if x < count {
                k[x]
            } else {
                0.0
            };
            let scaled = w * f64::from(1u32 << PRECISION_BITS);
            *slot = if w < 0.0 {
                (-0.5 + scaled) as i32
            } else {
                (0.5 + scaled) as i32
            };
        }
        bounds.push((xmin, count));
    }
    Coefficients { bounds, ksize, kk }
}

fn clip8(value: i32) -> u8 {
    (value >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Most pixels of a resized image (8192 x 8192): far more than a processor
/// asks for, few enough that corrupt settings cannot exhaust memory.
pub const MAX_RESIZED_PIXELS: u64 = 1 << 26;

/// Resizes like Pillow's `Image.resize((width, height), filter)` on an RGB
/// image: a horizontal pass, then a vertical one, each on 8-bit values with
/// fixed-point coefficients (bit-exact for the convolution filters).
/// Resizing to the same size returns a copy, as Pillow does. More than
/// [`MAX_RESIZED_PIXELS`] are refused.
pub fn resize(image: &Image, width: u32, height: u32, filter: Resample) -> Result<Image> {
    if width == 0 || height == 0 {
        return Err(media_error(format!("resize to {width}x{height}")));
    }
    if (width, height) == (image.width, image.height) {
        return Ok(image.clone());
    }
    if u64::from(width) * u64::from(height) > MAX_RESIZED_PIXELS {
        return Err(media_error(format!(
            "resize to {width}x{height}: at most {MAX_RESIZED_PIXELS} pixels"
        )));
    }
    // The image after the horizontal pass, before the vertical one.
    let between = u64::from(image.height) * u64::from(width);
    if between > 4 * MAX_RESIZED_PIXELS {
        return Err(media_error(format!(
            "a {}x{} image is too tall to be resized to {width}x{height}",
            image.width, image.height
        )));
    }
    if filter == Resample::Nearest {
        return Ok(resize_nearest(image, width, height));
    }
    let (in_w, in_h) = (image.width as usize, image.height as usize);
    let (out_w, out_h) = (width as usize, height as usize);
    let horizontal = precompute(in_w, out_w, filter);
    let vertical = precompute(in_h, out_h, filter);
    // Rows of the input the vertical pass reads.
    let first = vertical.bounds[0].0;
    let last = vertical
        .bounds
        .last()
        .map_or(in_h, |&(start, count)| start + count);

    let half = 1i32 << (PRECISION_BITS - 1);
    let (mut src, mut src_w, mut row_offset) = (image.rgb.clone(), in_w, 0usize);
    if out_w != in_w {
        let rows = last - first;
        let mut tmp = vec![0u8; rows * out_w * 3];
        for y in 0..rows {
            let in_row = &image.rgb[(y + first) * in_w * 3..][..in_w * 3];
            let out_row = &mut tmp[y * out_w * 3..][..out_w * 3];
            for (xx, &(xmin, count)) in horizontal.bounds.iter().enumerate() {
                let k = &horizontal.kk[xx * horizontal.ksize..][..count];
                for c in 0..3 {
                    let mut acc = half;
                    for (x, &w) in k.iter().enumerate() {
                        acc += i32::from(in_row[(xmin + x) * 3 + c]) * w;
                    }
                    out_row[xx * 3 + c] = clip8(acc);
                }
            }
        }
        src = tmp;
        src_w = out_w;
        row_offset = first;
    }
    if out_h == in_h {
        return Image::from_rgb(width, height, src);
    }
    let mut out = vec![0u8; out_w * out_h * 3];
    let stride = src_w * 3;
    for (yy, &(ymin, count)) in vertical.bounds.iter().enumerate() {
        let k = &vertical.kk[yy * vertical.ksize..][..count];
        let start = ymin - row_offset;
        for x in 0..src_w * 3 {
            let mut acc = half;
            for (y, &w) in k.iter().enumerate() {
                acc += i32::from(src[(start + y) * stride + x]) * w;
            }
            out[yy * stride + x] = clip8(acc);
        }
    }
    Image::from_rgb(width, height, out)
}

/// Pillow's nearest-neighbour resize: output pixel `x` reads input pixel
/// `floor((x + 0.5) · in / out)`.
fn resize_nearest(image: &Image, width: u32, height: u32) -> Image {
    let (in_w, in_h) = (image.width as usize, image.height as usize);
    let (out_w, out_h) = (width as usize, height as usize);
    let pick = |i: usize, n_in: usize, n_out: usize| {
        (((i as f64 + 0.5) * n_in as f64 / n_out as f64) as usize).min(n_in - 1)
    };
    let mut rgb = Vec::with_capacity(out_w * out_h * 3);
    for y in 0..out_h {
        let sy = pick(y, in_h, out_h);
        for x in 0..out_w {
            let sx = pick(x, in_w, out_w);
            rgb.extend_from_slice(&image.rgb[(sy * in_w + sx) * 3..][..3]);
        }
    }
    Image { width, height, rgb }
}

/// Channel-first f32 values of `image`: `(v · rescale - mean[c]) / std[c]`,
/// computed like the `transformers` processors (the rescale in f64 rounded
/// to f32, the normalization in f32).
pub fn normalize(image: &Image, rescale: f64, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let n = image.width as usize * image.height as usize;
    let mut out = vec![0f32; 3 * n];
    for (i, px) in image.rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            let v = (f64::from(px[c]) * rescale) as f32;
            out[c * n + i] = (v - mean[c]) / std[c];
        }
    }
    out
}

/// A processor's settings: `preprocessor_config.json` (or
/// `video_preprocessor_config.json`) with the keys of
/// `processor_config.json` added.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProcessorConfig {
    /// The merged keys.
    pub values: Map<String, Value>,
}

impl ProcessorConfig {
    /// Merges the JSON objects of the processor files, later files
    /// overriding earlier ones; a `processor_config.json` whose image
    /// processor settings sit under `image_processor` is flattened.
    pub fn from_files(files: &[&[u8]]) -> Result<Self> {
        let mut values = Map::new();
        for bytes in files {
            let parsed: Value = serde_json::from_slice(bytes).map_err(|e| Error::InvalidFile {
                file: "processor config".to_owned(),
                reason: e.to_string(),
            })?;
            let Value::Object(map) = parsed else {
                return Err(Error::InvalidFile {
                    file: "processor config".to_owned(),
                    reason: "expected a JSON object".to_owned(),
                });
            };
            for (key, value) in map {
                match (key.as_str(), value) {
                    ("image_processor" | "video_processor", Value::Object(nested)) => {
                        values.extend(nested);
                    }
                    (_, value) => {
                        values.insert(key, value);
                    }
                }
            }
        }
        Ok(Self { values })
    }

    /// These settings with the keys of `overrides` replacing theirs.
    pub fn with_overrides(&self, overrides: &Map<String, Value>) -> Self {
        let mut values = self.values.clone();
        for (key, value) in overrides {
            values.insert(key.clone(), value.clone());
        }
        Self { values }
    }

    /// A value by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.values.get(key).filter(|v| !v.is_null())
    }

    /// A non-negative integer, `None` when absent.
    pub fn usize(&self, key: &str) -> Option<usize> {
        self.get(key)?
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
    }

    /// An integer under `key.sub` (e.g. `size.longest_edge`).
    pub fn nested_usize(&self, key: &str, sub: &str) -> Option<usize> {
        self.get(key)?
            .get(sub)?
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
    }

    /// A number, `None` when absent.
    pub fn f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    /// A flag, `default` when absent.
    pub fn flag(&self, key: &str, default: bool) -> bool {
        self.get(key).and_then(Value::as_bool).unwrap_or(default)
    }

    /// Three per-channel numbers (`image_mean`, `image_std`), or `default`.
    pub fn channels(&self, key: &str, default: [f32; 3]) -> [f32; 3] {
        match self.get(key) {
            Some(Value::Array(items)) if items.len() == 3 => {
                let mut out = default;
                for (slot, item) in out.iter_mut().zip(items) {
                    if let Some(v) = item.as_f64() {
                        *slot = v as f32;
                    }
                }
                out
            }
            Some(Value::Number(n)) => n.as_f64().map_or(default, |v| [v as f32; 3]),
            _ => default,
        }
    }

    /// The resampling filter (`resample`), or `default`.
    pub fn resample(&self, default: Resample) -> Resample {
        self.get("resample")
            .and_then(Value::as_u64)
            .and_then(Resample::from_pil)
            .unwrap_or(default)
    }

    /// `rescale_factor` (default 1/255), applied when `do_rescale` is on.
    pub fn rescale(&self) -> f64 {
        if self.flag("do_rescale", true) {
            self.f64("rescale_factor").unwrap_or(1.0 / 255.0)
        } else {
            1.0
        }
    }

    /// `image_mean` and `image_std` when `do_normalize` is on (defaults
    /// `default_mean`, `default_std`), else zeros and ones.
    pub fn normalization(
        &self,
        default_mean: [f32; 3],
        default_std: [f32; 3],
    ) -> ([f32; 3], [f32; 3]) {
        if self.flag("do_normalize", true) {
            (
                self.channels("image_mean", default_mean),
                self.channels("image_std", default_std),
            )
        } else {
            ([0.0; 3], [1.0; 3])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> Image {
        let rgb = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [
                    (x * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    ((x + y) % 256) as u8,
                ]
            })
            .collect();
        Image::from_rgb(w, h, rgb).unwrap()
    }

    #[test]
    fn builds_from_rgba_and_crops() {
        let img = Image::from_rgba(2, 1, &[1, 2, 3, 255, 4, 5, 6, 0]).unwrap();
        // A transparent pixel is white.
        assert_eq!(img.rgb(), [1, 2, 3, 255, 255, 255]);
        assert!(Image::from_rgba(2, 2, &[0; 8]).is_err());
        let crop = gradient(8, 6).crop(2, 1, 3, 2).unwrap();
        assert_eq!((crop.width(), crop.height()), (3, 2));
        assert_eq!(&crop.rgb()[..3], &gradient(8, 6).rgb()[(8 + 2) * 3..][..3]);
        assert!(gradient(8, 6).crop(6, 0, 3, 1).is_err());
    }

    #[test]
    fn sizes_that_wrap_are_refused() {
        let img = gradient(8, 6);
        // Sizes whose product, or whose sum with a corner, wraps to a small
        // number in 32 bits.
        assert!(Image::from_rgb(65536, 65536, Vec::new()).is_err());
        assert!(Image::from_rgba(65536, 65536, &[]).is_err());
        assert!(Image::from_rgba(u32::MAX, u32::MAX, &[]).is_err());
        assert!(img.crop(1, 0, u32::MAX, 1).is_err());
        assert!(img.crop(0, 1, 1, u32::MAX).is_err());
    }

    #[test]
    fn absurd_resizes_are_refused() {
        let img = Image::from_rgb(1, 1, vec![1, 2, 3]).unwrap();
        for filter in [Resample::Nearest, Resample::Bicubic] {
            assert!(resize(&img, u32::MAX, u32::MAX, filter).is_err());
            assert!(resize(&img, 65536, 65536, filter).is_err());
            assert!(resize(&img, 64, 1, filter).is_ok());
        }
        // A small result, but 2^31 pixels between the two passes.
        let tall = Image::from_rgb(1, 1 << 21, vec![7; 3 << 21]).unwrap();
        assert!(resize(&tall, 1024, 1, Resample::Bicubic).is_err());
    }

    #[test]
    fn resize_keeps_constant_images_and_same_sizes() {
        let flat = Image::from_rgb(7, 5, [10u8, 200, 99].repeat(35)).unwrap();
        for filter in [
            Resample::Lanczos,
            Resample::Bicubic,
            Resample::Bilinear,
            Resample::Box,
            Resample::Hamming,
            Resample::Nearest,
        ] {
            for (w, h) in [(3, 2), (16, 11), (7, 9)] {
                let out = resize(&flat, w, h, filter).unwrap();
                assert!(
                    out.rgb().chunks(3).all(|p| p == [10, 200, 99]),
                    "{filter:?} {w}x{h}"
                );
            }
        }
        let g = gradient(9, 4);
        assert_eq!(resize(&g, 9, 4, Resample::Lanczos).unwrap(), g);
    }

    #[test]
    fn resize_matches_pillow() {
        // Pillow 11.3: Image.frombytes("RGB", (4, 2), bytes(range(24)))
        // .resize((3, 3), LANCZOS / BICUBIC / BILINEAR).tobytes().
        let img = Image::from_rgb(4, 2, (0..24).collect()).unwrap();
        let cases = [
            (
                Resample::Lanczos,
                [
                    0, 0, 1, 4, 5, 6, 8, 9, 10, 6, 7, 8, 11, 12, 13, 15, 16, 17, 13, 14, 15, 18,
                    19, 20, 22, 23, 24,
                ],
            ),
            (
                Resample::Bicubic,
                [
                    0, 1, 2, 4, 5, 6, 7, 8, 9, 7, 8, 9, 11, 12, 13, 14, 15, 16, 14, 15, 16, 18, 19,
                    20, 21, 22, 23,
                ],
            ),
            (
                Resample::Bilinear,
                [
                    1, 2, 3, 5, 6, 7, 8, 9, 10, 7, 8, 9, 11, 12, 13, 14, 15, 16, 13, 14, 15, 17,
                    18, 19, 20, 21, 22,
                ],
            ),
        ];
        for (filter, expected) in cases {
            assert_eq!(
                resize(&img, 3, 3, filter).unwrap().rgb(),
                expected,
                "{filter:?}"
            );
        }
    }

    #[test]
    fn normalizes_channel_first() {
        let img = Image::from_rgb(2, 1, vec![0, 255, 51, 255, 0, 102]).unwrap();
        let v = normalize(&img, 1.0 / 255.0, [0.5; 3], [0.5; 3]);
        assert_eq!(v, [-1.0, 1.0, 1.0, -1.0, -0.6, -0.19999999]);
    }

    #[test]
    fn transparency_is_composited_on_white() {
        let rgba = [10, 20, 30, 255, 10, 20, 30, 0, 200, 100, 0, 128];
        let image = Image::from_rgba(3, 1, &rgba).unwrap();
        // Pillow: Image.alpha_composite(white, image).convert("RGB").
        assert_eq!(image.rgb(), [10, 20, 30, 255, 255, 255, 227, 177, 127]);
    }

    #[test]
    fn video_sampling_spreads_frames() {
        let frames: Vec<Image> = (0..10)
            .map(|i| Image::from_rgb(1, 1, vec![i, 0, 0]).unwrap())
            .collect();
        let video = Video::from_frames(frames, 2.0).unwrap();
        let picked = video.subsample(4);
        let ids: Vec<u8> = picked.frames.iter().map(|f| f.rgb()[0]).collect();
        assert_eq!(ids, [0, 3, 6, 9]);
        assert_eq!(picked.timestamps, [0.0, 1.5, 3.0, 4.5]);
        assert_eq!(video.subsample(20).frames.len(), 10);
        assert_ne!(video.fingerprint(), picked.fingerprint());
        // 5 seconds at 1 frame per second.
        assert_eq!(video.sample(1.0, 64).frames.len(), 5);
        assert_eq!(video.sample(1.0, 3).frames.len(), 3);
        // `np.linspace(0, 7, 4)`: rounded or truncated.
        assert_eq!(linspace_indices(0, 7, 4, true), [0, 2, 5, 7]);
        assert_eq!(linspace_indices(0, 7, 4, false), [0, 2, 4, 7]);
        assert_eq!(linspace_indices(0, 5, 3, true), [0, 2, 5]);
        assert_eq!(video.select(&[1, 1, 4]).timestamps, [0.5, 2.0]);
    }

    #[test]
    fn processor_config_merges_files() {
        let pre =
            br#"{"size": {"longest_edge": 2048}, "resample": 1, "image_mean": [0.5, 0.5, 0.5]}"#;
        let proc = br#"{"image_seq_len": 64, "image_processor": {"do_resize": false}}"#;
        let config = ProcessorConfig::from_files(&[pre, proc]).unwrap();
        assert_eq!(config.nested_usize("size", "longest_edge"), Some(2048));
        assert_eq!(config.usize("image_seq_len"), Some(64));
        assert!(!config.flag("do_resize", true));
        assert_eq!(config.resample(Resample::Bicubic), Resample::Lanczos);
        assert_eq!(config.channels("image_mean", [0.0; 3]), [0.5; 3]);
        assert_eq!(config.channels("image_std", [0.25; 3]), [0.25; 3]);
    }
}
