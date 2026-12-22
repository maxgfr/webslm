//! Text-to-image generation with latent diffusion pipelines in the
//! `diffusers` layout: Stable Diffusion 1.x / 2.x UNets and their few-step
//! distillations (SDXS, SD-Turbo, LCM), and Sana-Sprint, a few-step
//! linear-attention diffusion transformer.
//!
//! [`DiffusionModel::load`] reads `model_index.json`, the tokenizer, the
//! scheduler and three networks, each from its own folder:
//!
//! - the text encoder: CLIP ([`clip`]) for UNets, run once per prompt
//!   (twice with classifier-free guidance, for the negative prompt), or
//!   Gemma 2 ([`gemma`]) for Sana;
//! - the denoiser, run once per step: the UNet ([`unet`]) or Sana's
//!   transformer ([`sana`]);
//! - the image decoder ([`autoencoder`]): TAESD (`AutoencoderTiny`), the
//!   full VAE (`AutoencoderKL`) or DC-AE (`AutoencoderDC`, [`dc_ae`]); for
//!   UNet pipelines another decoder can replace the pipeline's own.
//!
//! Latents live on the host between steps (a 512x512 image has 64x64x4 of
//! them): the scheduler ([`webslm_core::diffusion::Scheduler`], or the
//! TrigFlow updates of Sana-Sprint's `SCMScheduler`) and the guidance mix
//! run in f32 on the host, the networks on the backend. Initial latents
//! come from [`webslm_core::diffusion::gaussian_noise`], so a seed gives
//! the same image on the CPU, the GPU and in WebAssembly (up to each
//! backend's rounding).

pub mod autoencoder;
pub mod clip;
pub mod dc_ae;
pub mod gemma;
pub mod layers;
pub mod sana;
pub mod unet;

use serde_json::Value;
use webslm_core::checkpoint::Checkpoint;
use webslm_core::diffusion::{
    CLIP_MAX_TOKENS, MODEL_INDEX_FILE, PipelineIndex, Scheduler, SchedulerConfig, clip_input_ids,
    clip_pad_token, clip_tokenizer, component_shard_index, component_weight_candidates,
    gaussian_noise, sana_prompt, scm_network_time, scm_sin_cos, scm_timesteps, to_rgba,
};
use webslm_core::size::product;
use webslm_core::source::read_optional;
use webslm_core::{Tokenizer, WeightFormat, WeightSource};
use webslm_ops::Backend;

use self::autoencoder::Decoder;
use self::clip::ClipTextEncoder;
use self::gemma::GemmaTextEncoder;
use self::layers::Image;
use self::sana::SanaTransformer;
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
    /// Storage format of the text encoder's weights, when it differs:
    /// Sana's Gemma 2 encoder takes 5.2 GB in f16, 2.8 GB in Q8_0 and
    /// 1.5 GB in Q4_0. `None`: [`DiffusionLoadOptions::weight_format`].
    pub text_encoder_format: Option<WeightFormat>,
}

impl Default for DiffusionLoadOptions {
    fn default() -> Self {
        Self {
            weight_format: WeightFormat::F16,
            text_encoder_format: None,
        }
    }
}

impl DiffusionLoadOptions {
    /// Every component in `format`.
    pub fn with_format(format: WeightFormat) -> Self {
        Self {
            weight_format: format,
            text_encoder_format: None,
        }
    }

    /// The format of the text encoder's weights.
    pub fn text_format(&self) -> WeightFormat {
        self.text_encoder_format.unwrap_or(self.weight_format)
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
    if rgba.len() as u64 != product(&[width, height, 4]) {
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
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionInfo {
    /// `model_index.json`'s `_class_name`.
    pub pipeline: String,
    /// `"tiny"` (TAESD), `"kl"` (full VAE) or `"dc"` (DC-AE).
    pub decoder: &'static str,
    /// The scheduler's class.
    pub scheduler: String,
    /// Image sizes must be multiples of this.
    pub size_multiple: usize,
    /// Text encoder width (the denoiser's context).
    pub text_hidden: usize,
    /// The side the model was trained at, in pixels (512 for SD 1.5 and
    /// SDXS, 1024 for Sana-Sprint): the default width and height.
    pub default_size: usize,
    /// The pipeline's default number of steps (1 for SDXS and UNets
    /// generally, 2 for Sana-Sprint).
    pub default_steps: usize,
    /// The pipeline's default guidance scale (0 for distilled UNets: no
    /// classifier-free guidance; 4.5 for Sana-Sprint, whose transformer
    /// embeds it).
    pub default_guidance: f32,
}

impl DiffusionInfo {
    /// [`ImageOptions::default`] with this pipeline's size, steps and
    /// guidance.
    pub fn default_options(&self) -> ImageOptions {
        ImageOptions {
            width: self.default_size,
            height: self.default_size,
            steps: self.default_steps,
            guidance: self.default_guidance,
            ..ImageOptions::default()
        }
    }
}

/// A UNet pipeline's own parts.
struct UnetParts<B: Backend> {
    tokenizer: Tokenizer,
    pad_id: u32,
    text_encoder: ClipTextEncoder<B>,
    unet: UNet<B>,
    scheduler: SchedulerConfig,
}

/// Sana-Sprint's own parts.
struct SanaParts<B: Backend> {
    tokenizer: Tokenizer,
    text_encoder: GemmaTextEncoder<B>,
    transformer: SanaTransformer<B>,
    /// `SCMScheduler`'s `sigma_data`: the standard deviation of the noise.
    sigma_data: f32,
}

/// The text encoder and denoiser of a pipeline.
enum Denoiser<B: Backend> {
    Unet(Box<UnetParts<B>>),
    Sana(Box<SanaParts<B>>),
}

/// A text-to-image pipeline on a backend.
pub struct DiffusionModel<B: Backend> {
    backend: B,
    denoiser: Denoiser<B>,
    decoder: Decoder<B>,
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

/// The weight files of `component` the source has: its single file (half
/// precision first), else the shards its index lists.
async fn component_files<S: WeightSource>(source: &S, component: &str) -> Result<Vec<String>> {
    let candidates = component_weight_candidates(component);
    for file in &candidates {
        match source.read(file, Some(0..8)).await {
            Ok(_) => return Ok(vec![file.clone()]),
            Err(e) if e.is_not_found() => {}
            Err(e) => return Err(e.into()),
        }
    }
    let index = component_shard_index(component);
    if let Some(bytes) = read_optional(source, &index).await? {
        let json: Value = serde_json::from_slice(&bytes).map_err(|e| {
            ModelError::Core(webslm_core::Error::InvalidFile {
                file: index.clone(),
                reason: e.to_string(),
            })
        })?;
        let dir = index.rsplit_once('/').map_or("", |(d, _)| d);
        let mut files: Vec<String> = json
            .get("weight_map")
            .and_then(Value::as_object)
            .map(|m| {
                m.values()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        files.sort();
        files.dedup();
        if !files.is_empty() {
            return Ok(files
                .into_iter()
                .map(|f| {
                    if dir.is_empty() {
                        f
                    } else {
                        format!("{dir}/{f}")
                    }
                })
                .collect());
        }
    }
    Err(ModelError::Core(webslm_core::Error::NoWeights {
        looked_for: format!("{}, {index}", candidates.join(", ")),
    }))
}

/// Opens one component's checkpoint.
async fn open_component<'a, S: WeightSource>(
    source: &'a S,
    component: &str,
) -> Result<Checkpoint<&'a S>> {
    let files = component_files(source, component).await?;
    Ok(Checkpoint::open_files(source, files).await?)
}

/// The image decoder: `decoder`'s when given, else the pipeline's `vae/`.
async fn load_decoder<S: WeightSource, D: WeightSource, B: Backend>(
    source: &S,
    decoder: Option<&D>,
    backend: &B,
    format: WeightFormat,
) -> Result<(Value, Decoder<B>)> {
    match decoder {
        Some(d) => {
            let config = read_json(d, "config.json").await?;
            let checkpoint = open_component(d, "").await?;
            let loader = Loader::new(&checkpoint, backend, format);
            let decoder = Decoder::load(&loader, &config).await?;
            Ok((config, decoder))
        }
        None => {
            let config = read_json(source, "vae/config.json").await?;
            let checkpoint = open_component(source, "vae").await?;
            let loader = Loader::new(&checkpoint, backend, format);
            let decoder = Decoder::load(&loader, &config).await?;
            Ok((config, decoder))
        }
    }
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

/// Largest size a component's config may ask for: no head count, width or
/// latent side is close to it, and two of them multiplied fit in 64 bits.
const MAX_SIZE: u64 = 1 << 20;

/// Most levels of an image decoder or a UNet; each doubles the sizes, and
/// images have at most [`MAX_IMAGE_SIDE`] pixels a side.
pub(crate) const MAX_LEVELS: usize = 12;

/// The size `key` of a component's `config`, `None` when it has none. A
/// value above [`MAX_SIZE`] is refused.
pub(crate) fn size_field(config: &Value, key: &str) -> Result<Option<usize>> {
    match config.get(key).and_then(Value::as_u64) {
        Some(n) if n > MAX_SIZE => Err(ModelError::Weights(format!(
            "config.json: {key} = {n} (at most {MAX_SIZE} is supported)"
        ))),
        n => Ok(n.map(|n| n as usize)),
    }
}

/// Pixels per latent of an autoencoder config: `2^(levels - 1)`, which must
/// be what `decoder` upsamples by.
fn vae_scale<B: Backend>(config: &Value, decoder: &Decoder<B>) -> Result<usize> {
    // diffusers: `2 ** (len(vae.config.block_out_channels) - 1)`.
    let levels = config
        .get("block_out_channels")
        .or_else(|| config.get("decoder_block_out_channels"))
        .and_then(Value::as_array)
        .map_or(4, Vec::len);
    let scale = (levels <= MAX_LEVELS).then(|| 1 << levels.saturating_sub(1));
    scale
        .filter(|&scale| decoder.upsampling() == Some(scale))
        .ok_or_else(|| {
            ModelError::Weights(format!(
                "the image decoder upsamples by {:?}, its config has {levels} levels",
                decoder.upsampling()
            ))
        })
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
        if index.class_of("transformer") == Some("SanaTransformer2DModel") {
            return Self::load_sana(source, decoder, backend, options, &index).await;
        }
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
        let loader = Loader::new(&checkpoint, &backend, options.text_format());
        let text_encoder = ClipTextEncoder::load(&loader, &text_config).await?;
        drop(checkpoint);

        let unet_config = read_json(source, "unet/config.json").await?;
        let checkpoint = open_component(source, "unet").await?;
        let loader = Loader::new(&checkpoint, &backend, format);
        let unet = UNet::load(&loader, &unet_config).await?;
        drop(checkpoint);

        let (vae_config, decoder) = load_decoder(source, decoder, &backend, format).await?;
        if decoder.latent_channels() != unet.in_channels() {
            return Err(ModelError::Weights(format!(
                "the decoder reads {} latent channels, the UNet makes {}",
                decoder.latent_channels(),
                unet.in_channels()
            )));
        }
        backend.synchronize().await.map_err(backend_error)?;
        let vae_scale = vae_scale(&vae_config, &decoder)?;
        let sample_size = size_field(&unet_config, "sample_size")?.unwrap_or(64);
        let info = DiffusionInfo {
            pipeline: index.class_name.clone(),
            decoder: decoder.kind(),
            scheduler: scheduler.class_name.clone(),
            size_multiple: vae_scale * unet.size_multiple(),
            text_hidden: text_encoder.hidden(),
            default_size: sample_size * vae_scale,
            default_steps: 1,
            default_guidance: 0.0,
        };
        Ok(Self {
            backend,
            denoiser: Denoiser::Unet(Box::new(UnetParts {
                tokenizer,
                pad_id,
                text_encoder,
                unet,
                scheduler,
            })),
            decoder,
            vae_scale,
            info,
        })
    }

    /// Loads a Sana-Sprint pipeline: Gemma 2, the Sana transformer and
    /// DC-AE (or `decoder`).
    async fn load_sana<S: WeightSource, D: WeightSource>(
        source: &S,
        decoder: Option<&D>,
        backend: B,
        options: &DiffusionLoadOptions,
        index: &PipelineIndex,
    ) -> Result<Self> {
        let scheduler_class = index.class_of("scheduler").unwrap_or("SCMScheduler");
        let scheduler = read_json(source, "scheduler/scheduler_config.json").await?;
        let prediction = scheduler
            .get("prediction_type")
            .and_then(Value::as_str)
            .unwrap_or("trigflow");
        if scheduler_class != "SCMScheduler" || prediction != "trigflow" {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "Sana with `{scheduler_class}` ({prediction}): only Sana-Sprint's SCMScheduler is supported"
            )));
        }
        let sigma_data = scheduler
            .get("sigma_data")
            .and_then(Value::as_f64)
            .unwrap_or(0.5) as f32;
        if !(sigma_data.is_finite() && sigma_data > 0.0) {
            return Err(ModelError::Weights(format!(
                "scheduler: sigma_data = {sigma_data}"
            )));
        }
        let tokenizer =
            Tokenizer::from_bytes(&source.read("tokenizer/tokenizer.json", None).await?)?;
        let format = options.weight_format;

        let text_config = read_json(source, "text_encoder/config.json").await?;
        let checkpoint = open_component(source, "text_encoder").await?;
        let loader = Loader::new(&checkpoint, &backend, options.text_format());
        let text_encoder = GemmaTextEncoder::load(&loader, &text_config).await?;
        drop(checkpoint);

        let config = read_json(source, "transformer/config.json").await?;
        let checkpoint = open_component(source, "transformer").await?;
        let loader = Loader::new(&checkpoint, &backend, format);
        let transformer = SanaTransformer::load(&loader, &config).await?;
        drop(checkpoint);
        if transformer.caption_channels() != text_encoder.hidden() {
            return Err(ModelError::Weights(format!(
                "the transformer reads text of {} values, the text encoder makes {}",
                transformer.caption_channels(),
                text_encoder.hidden()
            )));
        }

        let (vae_config, decoder) = load_decoder(source, decoder, &backend, format).await?;
        if decoder.latent_channels() != transformer.in_channels() {
            return Err(ModelError::Weights(format!(
                "the decoder reads {} latent channels, the transformer makes {}",
                decoder.latent_channels(),
                transformer.in_channels()
            )));
        }
        backend.synchronize().await.map_err(backend_error)?;
        let vae_scale = vae_scale(&vae_config, &decoder)?;
        let sample_size = size_field(&config, "sample_size")?.unwrap_or(32);
        let info = DiffusionInfo {
            pipeline: index.class_name.clone(),
            decoder: decoder.kind(),
            scheduler: scheduler_class.to_owned(),
            size_multiple: vae_scale,
            text_hidden: text_encoder.hidden(),
            default_size: sample_size * vae_scale,
            default_steps: 2,
            default_guidance: 4.5,
        };
        Ok(Self {
            backend,
            denoiser: Denoiser::Sana(Box::new(SanaParts {
                tokenizer,
                text_encoder,
                transformer,
                sigma_data,
            })),
            decoder,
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

    /// Image sizes must be multiples of this (pixels per latent times the
    /// denoiser's downsampling).
    pub fn size_multiple(&self) -> usize {
        self.info.size_multiple
    }

    /// The text encoder's hidden states the denoiser reads for `prompt`.
    async fn encode(&self, prompt: &str) -> Result<B::Tensor> {
        let b = &self.backend;
        match &self.denoiser {
            Denoiser::Unet(p) => {
                let ids = clip_input_ids(&p.tokenizer, prompt, CLIP_MAX_TOKENS, p.pad_id)?;
                p.text_encoder.forward(b, &ids)
            }
            Denoiser::Sana(p) => {
                let prompt = sana_prompt(&p.tokenizer, prompt)?;
                let hidden = p.text_encoder.forward(b, &prompt.ids)?;
                select_rows(b, &hidden, &prompt.rows)
            }
        }
    }

    /// The text encoder's last hidden states for `prompt`, row-major: what
    /// the denoiser attends to (`[77, hidden]` for CLIP; for Sana, Gemma's
    /// rows of the start token and of the prompt's end, padding left out).
    pub async fn text_embeddings(&self, prompt: &str) -> Result<Vec<f32>> {
        let context = self.encode(prompt).await?;
        self.backend.read(&context).await.map_err(backend)
    }

    /// The prompt's token ids as the text encoder reads them: CLIP's start,
    /// prompt, end and padding; for Sana, the instruction and the prompt.
    pub fn input_ids(&self, prompt: &str) -> Result<Vec<u32>> {
        match &self.denoiser {
            Denoiser::Unet(p) => Ok(clip_input_ids(
                &p.tokenizer,
                prompt,
                CLIP_MAX_TOKENS,
                p.pad_id,
            )?),
            Denoiser::Sana(p) => Ok(sana_prompt(&p.tokenizer, prompt)?.ids),
        }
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

    /// The final latents of `prompt` (`[h / s * w / s, channels]`, channels
    /// last, `s` pixels per latent), before decoding.
    pub async fn denoise(
        &self,
        prompt: &str,
        options: &ImageOptions,
        progress: &mut dyn FnMut(ImageProgress) -> bool,
    ) -> Result<Vec<f32>> {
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
        match &self.denoiser {
            Denoiser::Unet(p) => self.denoise_unet(p, prompt, options, progress).await,
            Denoiser::Sana(p) => self.denoise_sana(p, prompt, options, progress).await,
        }
    }

    async fn denoise_unet(
        &self,
        parts: &UnetParts<B>,
        prompt: &str,
        options: &ImageOptions,
        progress: &mut dyn FnMut(ImageProgress) -> bool,
    ) -> Result<Vec<f32>> {
        let b = &self.backend;
        let unet = &parts.unet;
        let mut schedule = Scheduler::new(&parts.scheduler, options.steps)?;
        let guidance_dim = unet.guidance_embedding_dim();
        // LCM models read the guidance scale; others mix two predictions.
        let cfg = options.guidance > 1.0 && guidance_dim.is_none();
        if !progress(ImageProgress::Encoding) {
            return Err(ModelError::Cancelled);
        }
        let context = self.encode(prompt).await?;
        let uncond = if cfg {
            Some(self.encode(&options.negative_prompt).await?)
        } else {
            None
        };

        let channels = unet.in_channels();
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
            let cond = unet.forward(b, &input, t, &context, guidance)?;
            let mut output = b.read(&cond.data).await.map_err(backend)?;
            if let Some(uncond) = &uncond {
                let u = unet.forward(b, &input, t, uncond, None)?;
                let u = b.read(&u.data).await.map_err(backend)?;
                for (o, u) in output.iter_mut().zip(u) {
                    *o = u + options.guidance * (*o - u);
                }
            }
            let fresh = if schedule.needs_noise(step) {
                extra = extra.wrapping_add(NOISE_STREAM_STEP);
                let noise = gaussian_noise(extra, n);
                Some(to_channels_last(&noise, channels, lh * lw))
            } else {
                None
            };
            schedule.step(step, &output, &mut latents, fresh.as_deref())?;
        }
        Ok(latents)
    }

    /// Sana-Sprint's sampling (`SanaSprintPipeline` with `SCMScheduler`):
    /// TrigFlow angles from about π/2 down to 0; at each angle `t` the
    /// transformer reads the latents scaled to unit variance at network
    /// time `s = sin t / (sin t + cos t)`, its output becomes a velocity,
    /// then a clean prediction `x₀ = cos t · x - sin t · v`, renoised to
    /// the next angle with fresh noise. The guidance scale is an input of
    /// the transformer (no negative prompt).
    async fn denoise_sana(
        &self,
        parts: &SanaParts<B>,
        prompt: &str,
        options: &ImageOptions,
        progress: &mut dyn FnMut(ImageProgress) -> bool,
    ) -> Result<Vec<f32>> {
        let b = &self.backend;
        let transformer = &parts.transformer;
        let sigma = parts.sigma_data;
        if !progress(ImageProgress::Encoding) {
            return Err(ModelError::Cancelled);
        }
        let text = self.encode(prompt).await?;
        let context = transformer.context(b, &text)?;
        drop(text);

        let channels = transformer.in_channels();
        let (lh, lw) = (
            options.height / self.vae_scale,
            options.width / self.vae_scale,
        );
        let n = channels * lh * lw;
        let noise = gaussian_noise(options.seed, n);
        let mut latents = to_channels_last(&noise, channels, lh * lw);
        for v in &mut latents {
            *v *= sigma;
        }
        let angles = scm_timesteps(options.steps);
        let steps = options.steps;
        let mut extra = options.seed.wrapping_add(1);
        let mut denoised = Vec::new();
        for step in 0..steps {
            if !progress(ImageProgress::Denoising { step, steps }) {
                return Err(ModelError::Cancelled);
            }
            let (t, next) = (angles[step], angles[step + 1]);
            let s = scm_network_time(t);
            let norm = (s * s + (1.0 - s) * (1.0 - s)).sqrt();
            let input: Vec<f32> = latents.iter().map(|v| v / sigma * norm).collect();
            let image = Image {
                data: b.tensor(&input, [lh * lw, channels]).map_err(backend)?,
                height: lh,
                width: lw,
            };
            let out = transformer
                .forward(b, &image, s, options.guidance, &context)
                .await?;
            let out = b.read(&out).await.map_err(backend)?;
            let (a, c) = (1.0 - 2.0 * s, 1.0 - 2.0 * s + 2.0 * s * s);
            let (sin, cos) = scm_sin_cos(t);
            denoised = latents
                .iter()
                .zip(&input)
                .zip(&out)
                .map(|((&x, &i), &o)| {
                    let v = (a * i + c * o) / norm * sigma;
                    cos * x - sin * v
                })
                .collect();
            if next > 0.0 {
                extra = extra.wrapping_add(NOISE_STREAM_STEP);
                let fresh = to_channels_last(&gaussian_noise(extra, n), channels, lh * lw);
                let (sin, cos) = scm_sin_cos(next);
                latents = denoised
                    .iter()
                    .zip(&fresh)
                    .map(|(&x0, &z)| cos * x0 + sin * (z * sigma))
                    .collect();
            } else {
                latents.clone_from(&denoised);
            }
        }
        Ok(denoised.iter().map(|v| v / sigma).collect())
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
        let expected = product(&[lh, lw, self.decoder.latent_channels()]);
        if latents.len() as u64 != expected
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

/// The seed increment between two draws of fresh noise (LCM and SCM steps).
const NOISE_STREAM_STEP: u64 = 0x9e37_79b9_7f4a_7c15;

/// Rows `rows` of `x`, in order (runs of consecutive rows are sliced at
/// once).
fn select_rows<B: Backend>(b: &B, x: &B::Tensor, rows: &[usize]) -> Result<B::Tensor> {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        let start = rows[i];
        let mut len = 1;
        while i + len < rows.len() && rows[i + len] == start + len {
            len += 1;
        }
        parts.push(b.slice_rows(x, start, len).map_err(backend)?);
        i += len;
    }
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    b.concat_rows(&parts).map_err(backend)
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
