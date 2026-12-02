//! Text-to-image generation with latent diffusion pipelines in the
//! `diffusers` layout (Stable Diffusion 1.x / 2.x UNets and their few-step
//! distillations: SDXS, SD-Turbo, LCM).
//!
//! [`DiffusionModel::load`] reads `model_index.json`, the tokenizer, the
//! scheduler and three networks, each from its own folder:
//!
//! - the CLIP text encoder ([`clip`]), run once per prompt (twice with
//!   classifier-free guidance, for the negative prompt);
//! - the UNet ([`unet`]), run once per step (twice with guidance);
//! - the image decoder ([`autoencoder`]): TAESD (`AutoencoderTiny`) or the
//!   full VAE (`AutoencoderKL`); another decoder can replace the
//!   pipeline's own ([`DiffusionLoadOptions::decoder`]).
//!
//! Latents live on the host between steps (a 512x512 image has 64x64x4 of
//! them): the scheduler ([`webslm_core::diffusion::Scheduler`]) and the
//! guidance mix run in f32 on the host, the networks on the backend.
//! Initial latents come from [`webslm_core::diffusion::gaussian_noise`],
//! so a seed gives the same image on the CPU, the GPU and in WebAssembly
//! (up to each backend's rounding).

pub mod autoencoder;
pub mod clip;
pub mod layers;
pub mod unet;

use serde_json::Value;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::diffusion::{
    CLIP_MAX_TOKENS, MODEL_INDEX_FILE, PipelineIndex, Scheduler, SchedulerConfig, clip_input_ids,
    clip_pad_token, clip_tokenizer, component_weight_candidates, gaussian_noise, to_rgba,
};
use webslm_core::source::read_optional;
use webslm_core::{Tokenizer, WeightFormat, WeightSource};
use webslm_ops::Backend;

use self::autoencoder::Decoder;
use self::clip::ClipTextEncoder;
use self::layers::Image;
use self::unet::UNet;
use crate::blocks::Loader;
use crate::error::{ModelError, Result, backend};

/// Options of [`DiffusionModel::load`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiffusionLoadOptions {
    /// Storage format of the weights (convolutions whose patches do not
    /// fill whole blocks fall back to f16). Half precision halves the
    /// memory of f32 checkpoints for a negligible change in the image.
    pub weight_format: WeightFormat,
}

impl Default for DiffusionLoadOptions {
    fn default() -> Self {
        Self {
            weight_format: WeightFormat::F16,
        }
    }
}

/// Settings of one image.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageOptions {
    /// Image width in pixels, a multiple of [`DiffusionModel::size_multiple`].
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Denoising steps (1 for one-step models such as SDXS).
    pub steps: usize,
    /// Classifier-free guidance scale: above 1 the UNet also runs on the
    /// negative prompt and the two predictions are extrapolated; distilled
    /// models use 0 (or, for LCM models, read it as an input).
    pub guidance: f32,
    /// Seed of the initial noise.
    pub seed: u64,
    /// The negative prompt of classifier-free guidance.
    pub negative_prompt: String,
}

impl Default for ImageOptions {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            steps: 1,
            guidance: 0.0,
            seed: 0,
            negative_prompt: String::new(),
        }
    }
}

/// Largest width or height of an image, in pixels.
pub const MAX_IMAGE_SIDE: usize = 2048;

/// Largest number of denoising steps.
pub const MAX_IMAGE_STEPS: usize = 1000;

impl ImageOptions {
    /// Checks the size (1 to [`MAX_IMAGE_SIDE`] pixels; the model also
    /// wants multiples of its [`DiffusionModel::size_multiple`]), the steps
    /// (1 to [`MAX_IMAGE_STEPS`]) and the guidance (finite, at least 0).
    pub fn validate(&self) -> Result<()> {
        for (name, side) in [("width", self.width), ("height", self.height)] {
            if side == 0 || side > MAX_IMAGE_SIDE {
                return Err(ModelError::State(format!(
                    "{name} must be between 1 and {MAX_IMAGE_SIDE} pixels, got {side}"
                )));
            }
        }
        if self.steps == 0 || self.steps > MAX_IMAGE_STEPS {
            return Err(ModelError::State(format!(
                "steps must be between 1 and {MAX_IMAGE_STEPS}, got {}",
                self.steps
            )));
        }
        if !self.guidance.is_finite() || self.guidance < 0.0 {
            return Err(ModelError::State(format!(
                "guidance must be a finite number of at least 0, got {}",
                self.guidance
            )));
        }
        Ok(())
    }
}

/// Where generation is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageProgress {
    /// Encoding the prompt.
    Encoding,
    /// About to run denoising step `step` (0-based) of `steps`.
    Denoising { step: usize, steps: usize },
    /// Decoding the latents into pixels.
    Decoding,
}

/// A generated image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedImage {
    pub width: usize,
    pub height: usize,
    /// Row-major 8-bit RGBA, `width * height * 4` bytes.
    pub rgba: Vec<u8>,
    /// The seed used.
    pub seed: u64,
}

impl GeneratedImage {
    /// The image as a PNG file.
    pub fn to_png(&self) -> Result<Vec<u8>> {
        encode_png(self.width, self.height, &self.rgba)
    }
}

/// Encodes 8-bit RGBA pixels (row-major, `width * height * 4` bytes) as a
/// PNG file.
pub fn encode_png(width: usize, height: usize, rgba: &[u8]) -> Result<Vec<u8>> {
    let side = |v: usize| u32::try_from(v).ok().filter(|&v| v > 0);
    let (Some(w), Some(h)) = (side(width), side(height)) else {
        return Err(ModelError::State(format!("a {width}x{height} image")));
    };
    if rgba.len() != width * height * 4 {
        return Err(ModelError::State(format!(
            "{} bytes are not {width}x{height} RGBA pixels",
            rgba.len()
        )));
    }
    let failed = |e: png::EncodingError| ModelError::State(format!("PNG encoding: {e}"));
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(failed)?;
    writer.write_image_data(rgba).map_err(failed)?;
    writer.finish().map_err(failed)?;
    Ok(out)
}

/// Static facts about a loaded pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffusionInfo {
    /// `model_index.json`'s `_class_name`.
    pub pipeline: String,
    /// `"tiny"` (TAESD) or `"kl"` (full VAE).
    pub decoder: &'static str,
    /// The scheduler's class.
    pub scheduler: String,
    /// Image sizes must be multiples of this.
    pub size_multiple: usize,
    /// Text encoder width (the UNet's context).
    pub text_hidden: usize,
}

/// A text-to-image pipeline on a backend.
pub struct DiffusionModel<B: Backend> {
    backend: B,
    tokenizer: Tokenizer,
    pad_id: u32,
    text_encoder: ClipTextEncoder<B>,
    unet: UNet<B>,
    decoder: Decoder<B>,
    scheduler: SchedulerConfig,
    /// Pixels per latent along each axis.
    vae_scale: usize,
    info: DiffusionInfo,
}

async fn read_json<S: WeightSource>(source: &S, file: &str) -> Result<Value> {
    let bytes = source.read(file, None).await?;
    serde_json::from_slice(&bytes).map_err(|e| {
        ModelError::Core(webslm_core::Error::InvalidFile {
            file: file.to_owned(),
            reason: e.to_string(),
        })
    })
}

/// The first weight file of `component` the source has.
async fn component_file<S: WeightSource>(source: &S, component: &str) -> Result<String> {
    let candidates = component_weight_candidates(component);
    for file in &candidates {
        match source.read(file, Some(0..8)).await {
            Ok(_) => return Ok(file.clone()),
            Err(e) if e.is_not_found() => {}
            Err(e) => return Err(e.into()),
        }
    }
    Err(ModelError::Core(webslm_core::Error::NoWeights {
        looked_for: candidates.join(", "),
    }))
}

/// Opens one component's checkpoint.
async fn open_component<'a, S: WeightSource>(
    source: &'a S,
    component: &str,
) -> Result<Checkpoint<&'a S>> {
    let file = component_file(source, component).await?;
    Ok(Checkpoint::open_files(source, vec![file]).await?)
}

/// The tokenizer of a pipeline: `tokenizer/tokenizer.json` when present,
/// else CLIP's BPE from `vocab.json` and `merges.txt`; and its padding id.
async fn load_tokenizer<S: WeightSource>(source: &S) -> Result<(Tokenizer, u32)> {
    let tokenizer = match read_optional(source, "tokenizer/tokenizer.json").await? {
        Some(json) => Tokenizer::from_bytes(&json)?,
        None => {
            let vocab = source.read("tokenizer/vocab.json", None).await?;
            let merges = source.read("tokenizer/merges.txt", None).await?;
            clip_tokenizer(&vocab, &merges)?
        }
    };
    let mut pad = None;
    for file in [
        "tokenizer/special_tokens_map.json",
        "tokenizer/tokenizer_config.json",
    ] {
        if let Some(bytes) = read_optional(source, file).await?
            && let Ok(json) = serde_json::from_slice::<Value>(&bytes)
            && let Some(token) = clip_pad_token(&json)
        {
            pad = Some(token);
            break;
        }
    }
    let pad = pad.unwrap_or_else(|| "<|endoftext|>".to_owned());
    let pad_id = tokenizer.token_to_id(&pad).ok_or_else(|| {
        ModelError::Core(webslm_core::Error::Tokenizer(format!(
            "no id for the padding token `{pad}`"
        )))
    })?;
    Ok((tokenizer, pad_id))
}

/// Pixels per latent of an autoencoder config: `2^(levels - 1)`.
fn vae_scale(config: &Value) -> usize {
    // diffusers: `2 ** (len(vae.config.block_out_channels) - 1)`.
    let levels = config
        .get("block_out_channels")
        .or_else(|| config.get("decoder_block_out_channels"))
        .and_then(Value::as_array)
        .map_or(4, Vec::len);
    1 << levels.saturating_sub(1)
}

impl<B: Backend> DiffusionModel<B> {
    /// Loads a pipeline from `source` (a diffusers repository). With
    /// `decoder`, the image decoder comes from that source instead (a
    /// standalone autoencoder repository such as `madebyollin/taesd`:
    /// `config.json` and `diffusion_pytorch_model.safetensors` at its
    /// root).
    pub async fn load<S: WeightSource, D: WeightSource>(
        source: &S,
        decoder: Option<&D>,
        backend: B,
        options: &DiffusionLoadOptions,
    ) -> Result<Self> {
        let index = PipelineIndex::parse(&source.read(MODEL_INDEX_FILE, None).await?)?;
        let (tokenizer, pad_id) = load_tokenizer(source).await?;
        let mut scheduler =
            SchedulerConfig::parse(&source.read("scheduler/scheduler_config.json", None).await?)?;
        // `diffusers` builds the class `model_index.json` names, with the
        // folder's config.
        if let Some(class) = index.class_of("scheduler") {
            scheduler.class_name = class.to_owned();
        }
        // Check the schedule once (an unsupported spacing fails here).
        Scheduler::new(&scheduler, 1)?;
        let format = options.weight_format;

        let text_config = read_json(source, "text_encoder/config.json").await?;
        let checkpoint = open_component(source, "text_encoder").await?;
        let loader = Loader::new(&checkpoint, &backend, format);
        let text_encoder = ClipTextEncoder::load(&loader, &text_config).await?;
        drop(checkpoint);

        let unet_config = read_json(source, "unet/config.json").await?;
        let checkpoint = open_component(source, "unet").await?;
        let loader = Loader::new(&checkpoint, &backend, format);
        let unet = UNet::load(&loader, &unet_config).await?;
        drop(checkpoint);

        let (vae_config, decoder) = match decoder {
            Some(d) => {
                let config = read_json(d, "config.json").await?;
                let checkpoint = open_component(d, "").await?;
                let loader = Loader::new(&checkpoint, &backend, format);
                (config.clone(), Decoder::load(&loader, &config).await?)
            }
            None => {
                let config = read_json(source, "vae/config.json").await?;
                let checkpoint = open_component(source, "vae").await?;
                let loader = Loader::new(&checkpoint, &backend, format);
                (config.clone(), Decoder::load(&loader, &config).await?)
            }
        };
        if decoder.latent_channels() != unet.in_channels() {
            return Err(ModelError::Weights(format!(
                "the decoder reads {} latent channels, the UNet makes {}",
                decoder.latent_channels(),
                unet.in_channels()
            )));
        }
        backend.synchronize().await.map_err(backend_error)?;
        let vae_scale = vae_scale(&vae_config);
        let info = DiffusionInfo {
            pipeline: index.class_name.clone(),
            decoder: decoder.kind(),
            scheduler: scheduler.class_name.clone(),
            size_multiple: vae_scale * unet.size_multiple(),
            text_hidden: text_encoder.hidden(),
        };
        Ok(Self {
            backend,
            tokenizer,
            pad_id,
            text_encoder,
            unet,
            decoder,
            scheduler,
            vae_scale,
            info,
        })
    }

    /// The backend the model runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Facts about the pipeline.
    pub fn info(&self) -> &DiffusionInfo {
        &self.info
    }

    /// Image sizes must be multiples of this (8 pixels per latent times
    /// the UNet's downsampling).
    pub fn size_multiple(&self) -> usize {
        self.info.size_multiple
    }

    /// The text encoder's hidden states for `prompt`.
    fn encode(&self, prompt: &str) -> Result<B::Tensor> {
        let ids = clip_input_ids(&self.tokenizer, prompt, CLIP_MAX_TOKENS, self.pad_id)?;
        self.text_encoder.forward(&self.backend, &ids)
    }

    /// The text encoder's last hidden states for `prompt`, `[77, hidden]`
    /// row-major: what the UNet attends to.
    pub async fn text_embeddings(&self, prompt: &str) -> Result<Vec<f32>> {
        let context = self.encode(prompt)?;
        self.backend.read(&context).await.map_err(backend)
    }

    /// The prompt's token ids (start, prompt, end, padding), as the text
    /// encoder reads them.
    pub fn input_ids(&self, prompt: &str) -> Result<Vec<u32>> {
        Ok(clip_input_ids(
            &self.tokenizer,
            prompt,
            CLIP_MAX_TOKENS,
            self.pad_id,
        )?)
    }

    /// Generates an image for `prompt`. `progress` is called before each
    /// phase and step; returning `false` cancels ([`ModelError::Cancelled`]).
    pub async fn generate(
        &self,
        prompt: &str,
        options: &ImageOptions,
        progress: &mut dyn FnMut(ImageProgress) -> bool,
    ) -> Result<GeneratedImage> {
        let latents = self.denoise(prompt, options, progress).await?;
        if !progress(ImageProgress::Decoding) {
            return Err(ModelError::Cancelled);
        }
        let (lh, lw) = (
            options.height / self.vae_scale,
            options.width / self.vae_scale,
        );
        let pixels = self.decoder.decode(&self.backend, &latents, lh, lw).await?;
        Ok(GeneratedImage {
            width: options.width,
            height: options.height,
            rgba: to_rgba(&pixels),
            seed: options.seed,
        })
    }

    /// The final latents of `prompt` (`[h/8 * w/8, channels]`, channels
    /// last), before decoding.
    pub async fn denoise(
        &self,
        prompt: &str,
        options: &ImageOptions,
        progress: &mut dyn FnMut(ImageProgress) -> bool,
    ) -> Result<Vec<f32>> {
        let b = &self.backend;
        options.validate()?;
        let m = self.size_multiple();
        if options.width == 0
            || options.height == 0
            || !options.width.is_multiple_of(m)
            || !options.height.is_multiple_of(m)
        {
            return Err(ModelError::State(format!(
                "{}x{} pixels: width and height must be positive multiples of {m}",
                options.width, options.height
            )));
        }
        let mut schedule = Scheduler::new(&self.scheduler, options.steps)?;
        let guidance_dim = self.unet.guidance_embedding_dim();
        // LCM models read the guidance scale; others mix two predictions.
        let cfg = options.guidance > 1.0 && guidance_dim.is_none();
        if !progress(ImageProgress::Encoding) {
            return Err(ModelError::Cancelled);
        }
        let context = self.encode(prompt)?;
        let uncond = if cfg {
            Some(self.encode(&options.negative_prompt)?)
        } else {
            None
        };

        let channels = self.unet.in_channels();
        let (lh, lw) = (
            options.height / self.vae_scale,
            options.width / self.vae_scale,
        );
        let n = channels * lh * lw;
        let init = schedule.init_noise_sigma();
        // Noise in [channels, h, w] order, stored channels last.
        let noise = gaussian_noise(options.seed, n);
        let mut latents = to_channels_last(&noise, channels, lh * lw);
        for v in &mut latents {
            *v *= init;
        }
        let steps = schedule.len();
        // LCM steps add fresh noise, drawn from a stream after the initial
        // latents.
        let mut extra = options.seed.wrapping_add(1);
        let timesteps = schedule.timesteps().to_vec();
        for (step, &t) in timesteps.iter().enumerate() {
            if !progress(ImageProgress::Denoising { step, steps }) {
                return Err(ModelError::Cancelled);
            }
            let scale = schedule.input_scale(step);
            let input: Vec<f32> = latents.iter().map(|v| v * scale).collect();
            let input = Image {
                data: b.tensor(&input, [lh * lw, channels]).map_err(backend)?,
                height: lh,
                width: lw,
            };
            let guidance = guidance_dim.map(|_| options.guidance);
            let cond = self.unet.forward(b, &input, t, &context, guidance)?;
            let mut output = b.read(&cond.data).await.map_err(backend)?;
            if let Some(uncond) = &uncond {
                let u = self.unet.forward(b, &input, t, uncond, None)?;
                let u = b.read(&u.data).await.map_err(backend)?;
                for (o, u) in output.iter_mut().zip(u) {
                    *o = u + options.guidance * (*o - u);
                }
            }
            let fresh = if schedule.needs_noise(step) {
                extra = extra.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let noise = gaussian_noise(extra, n);
                Some(to_channels_last(&noise, channels, lh * lw))
            } else {
                None
            };
            schedule.step(step, &output, &mut latents, fresh.as_deref())?;
        }
        Ok(latents)
    }

    /// Decodes final latents (channels last) into RGBA pixels.
    pub async fn decode(&self, latents: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
        Ok(to_rgba(&self.decode_values(latents, width, height).await?))
    }

    /// Decodes final latents into the decoder's `[height * width, 3]`
    /// values (about `[-1, 1]`), before the conversion to 8 bits.
    pub async fn decode_values(
        &self,
        latents: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>> {
        let (lh, lw) = (height / self.vae_scale, width / self.vae_scale);
        let expected = lh * lw * self.decoder.latent_channels();
        if latents.len() != expected
            || !width.is_multiple_of(self.vae_scale)
            || !height.is_multiple_of(self.vae_scale)
        {
            return Err(ModelError::State(format!(
                "{} latents for a {width}x{height} image",
                latents.len()
            )));
        }
        self.decoder.decode(&self.backend, latents, lh, lw).await
    }
}

fn backend_error<E: std::error::Error + Send + Sync + 'static>(e: E) -> ModelError {
    backend(e)
}

/// `[channels, pixels]` values as `[pixels, channels]`.
pub fn to_channels_last(values: &[f32], channels: usize, pixels: usize) -> Vec<f32> {
    let mut out = vec![0f32; values.len()];
    for c in 0..channels {
        for p in 0..pixels {
            out[p * channels + c] = values[c * pixels + p];
        }
    }
    out
}
