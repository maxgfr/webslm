//! Text-to-image models: load and generation options, the description of a
//! loaded pipeline, progress events and PNG encoding, shared by both
//! bindings (`ImageModel` in `webslm-wasm` and `webslm-node`).

use serde::{Deserialize, Serialize};

use webslm_core::WeightFormat;
use webslm_models::{DiffusionInfo, DiffusionLoadOptions, ImageOptions, ImageProgress};

use crate::error::BindingError;
use crate::options::{Device, parse_json};

/// Options of `ImageModel.load`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImageLoadOptionsJs {
    /// Storage format of the weights: `"f16"` (default), `"f32"`, `"bf16"`,
    /// `"q8"`...
    pub format: Option<String>,
    /// Storage format of the text encoder's weights, when it differs from
    /// `format` (Sana-Sprint's Gemma 2 encoder: `"q8"` or `"q4"` to fit
    /// in the memory of a browser tab).
    pub text_format: Option<String>,
    /// `"auto"` (default), `"webgpu"` (or `"gpu"`) or `"cpu"`.
    pub device: Option<String>,
}

impl ImageLoadOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "image load options")
    }

    /// The requested device, `auto` when unset. Image models are
    /// compute-bound: `auto` picks the GPU whenever one is available.
    pub fn device(&self) -> Result<Device, BindingError> {
        match self.device {
            None => Ok(Device::Auto),
            Some(_) => crate::options::parse_device(self.device.as_deref()),
        }
    }

    pub fn to_load_options(&self) -> Result<DiffusionLoadOptions, BindingError> {
        let parse = |format: &str| {
            format
                .parse::<WeightFormat>()
                .map_err(|e| BindingError::invalid_argument(e.to_string()))
        };
        Ok(DiffusionLoadOptions {
            weight_format: self
                .format
                .as_deref()
                .map_or(Ok(WeightFormat::F16), parse)?,
            text_encoder_format: self.text_format.as_deref().map(parse).transpose()?,
        })
    }
}

/// Options of `ImageModel.generate`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImageOptionsJs {
    /// Width in pixels, a multiple of the model's `sizeMultiple` (default:
    /// the model's `defaultSize`, 512 for SDXS, 1024 for Sana-Sprint).
    pub width: Option<usize>,
    /// Height in pixels (default: the model's `defaultSize`).
    pub height: Option<usize>,
    /// Denoising steps (default: the model's `defaultSteps`).
    pub steps: Option<usize>,
    /// Guidance scale (default: the model's `defaultGuidance`, 0 for
    /// distilled UNets: no classifier-free guidance).
    pub guidance: Option<f32>,
    /// Seed of the initial noise (default 0), an integer below 2^53.
    pub seed: Option<u64>,
    /// What the image should not show (with `guidance` above 1).
    pub negative_prompt: Option<String>,
}

impl ImageOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "image options")
    }

    /// The options, unset fields taken from `defaults` (the model's:
    /// [`DiffusionInfo::default_options`]).
    pub fn to_image_options(&self, defaults: &ImageOptions) -> Result<ImageOptions, BindingError> {
        let options = ImageOptions {
            width: self.width.unwrap_or(defaults.width),
            height: self.height.unwrap_or(defaults.height),
            steps: self.steps.unwrap_or(defaults.steps),
            guidance: self.guidance.unwrap_or(defaults.guidance),
            seed: self.seed.unwrap_or(defaults.seed),
            negative_prompt: self.negative_prompt.clone().unwrap_or_default(),
        };
        validate_image_options(&options)?;
        Ok(options)
    }
}

/// Checks the size, step count and guidance of `options` (see
/// [`ImageOptions::validate`]).
pub fn validate_image_options(options: &ImageOptions) -> Result<(), BindingError> {
    options
        .validate()
        .map_err(|e| BindingError::invalid_argument(e.to_string()))
}

/// What `ImageModel.info()` reports.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageModelInfo {
    /// The pipeline class, e.g. `"StableDiffusionPipeline"`.
    pub pipeline: String,
    /// `"tiny"` (TAESD), `"kl"` (the full VAE) or `"dc"` (DC-AE).
    pub decoder: &'static str,
    /// The scheduler class, e.g. `"EulerDiscreteScheduler"`.
    pub scheduler: String,
    /// Width and height must be multiples of it.
    pub size_multiple: usize,
    /// Width of the text encoder's hidden states.
    pub text_hidden: usize,
    /// Default width and height, in pixels.
    pub default_size: usize,
    /// Default number of denoising steps.
    pub default_steps: usize,
    /// Default guidance scale.
    pub default_guidance: f32,
    /// `"cpu"` or `"webgpu"`.
    pub device: &'static str,
    /// The GPU adapter's name, when known.
    pub adapter: Option<String>,
    /// Why the requested device was not used, when it was not.
    pub device_note: Option<String>,
    /// The storage format of the weights.
    pub weight_format: &'static str,
    /// The storage format of the text encoder's weights.
    pub text_format: &'static str,
}

impl ImageModelInfo {
    pub fn new(info: &DiffusionInfo, gpu: bool, options: &DiffusionLoadOptions) -> Self {
        Self {
            pipeline: info.pipeline.clone(),
            decoder: info.decoder,
            scheduler: info.scheduler.clone(),
            size_multiple: info.size_multiple,
            text_hidden: info.text_hidden,
            default_size: info.default_size,
            default_steps: info.default_steps,
            default_guidance: info.default_guidance,
            device: if gpu { "webgpu" } else { "cpu" },
            adapter: None,
            device_note: None,
            weight_format: options.weight_format.as_str(),
            text_format: options.text_format().as_str(),
        }
    }
}

/// A progress event of `ImageModel.generate`, as passed to JavaScript:
/// `{ phase: "encoding" | "denoising" | "decoding", step, steps }` (`step`
/// and `steps` count denoising steps; `step` is the number done).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ImageProgressJs {
    pub phase: &'static str,
    pub step: usize,
    pub steps: usize,
}

impl ImageProgressJs {
    pub fn new(progress: ImageProgress, steps: usize) -> Self {
        match progress {
            ImageProgress::Encoding => Self {
                phase: "encoding",
                step: 0,
                steps,
            },
            ImageProgress::Denoising { step, steps } => Self {
                phase: "denoising",
                step,
                steps,
            },
            ImageProgress::Decoding => Self {
                phase: "decoding",
                step: steps,
                steps,
            },
        }
    }
}

/// Encodes 8-bit RGBA pixels (row-major, `width * height * 4` bytes) as a
/// PNG file.
pub fn encode_png(width: usize, height: usize, rgba: &[u8]) -> Result<Vec<u8>, BindingError> {
    webslm_models::encode_png(width, height, rgba)
        .map_err(|e| BindingError::invalid_argument(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_image_options() {
        let options = ImageOptionsJs::parse(
            r#"{"width": 256, "height": 128, "steps": 4, "guidance": 1.5, "seed": 9007199254740991, "negativePrompt": "blur"}"#,
        )
        .unwrap()
        .to_image_options(&ImageOptions::default())
        .unwrap();
        assert_eq!(
            (options.width, options.height, options.steps),
            (256, 128, 4)
        );
        assert_eq!(options.seed, (1u64 << 53) - 1);
        assert_eq!(options.negative_prompt, "blur");
        let defaults = ImageOptionsJs::parse("")
            .unwrap()
            .to_image_options(&ImageOptions::default())
            .unwrap();
        assert_eq!(defaults, ImageOptions::default());
        let sana = ImageOptions {
            width: 1024,
            height: 1024,
            steps: 2,
            guidance: 4.5,
            ..ImageOptions::default()
        };
        let from_model = ImageOptionsJs::parse(r#"{"steps": 1}"#)
            .unwrap()
            .to_image_options(&sana)
            .unwrap();
        assert_eq!(
            (from_model.width, from_model.steps, from_model.guidance),
            (1024, 1, 4.5)
        );
        for bad in [
            r#"{"width": 0}"#,
            r#"{"steps": 0}"#,
            r#"{"guidance": -1}"#,
            r#"{"width": 4096}"#,
            r#"{"size": 3}"#,
        ] {
            let parsed = ImageOptionsJs::parse(bad)
                .and_then(|o| o.to_image_options(&ImageOptions::default()));
            assert_eq!(
                parsed.unwrap_err().code,
                crate::error::INVALID_ARGUMENT,
                "{bad}"
            );
        }
    }

    #[test]
    fn parses_image_load_options() {
        let parsed = ImageLoadOptionsJs::parse(r#"{"device": "auto"}"#).unwrap();
        assert_eq!(parsed.device().unwrap(), Device::Auto);
        assert_eq!(
            parsed.to_load_options().unwrap().weight_format,
            WeightFormat::F16
        );
        let f32 = ImageLoadOptionsJs::parse(r#"{"format": "f32"}"#).unwrap();
        assert_eq!(
            f32.to_load_options().unwrap().weight_format,
            WeightFormat::F32
        );
        assert_eq!(f32.device().unwrap(), Device::Auto);
        assert_eq!(f32.to_load_options().unwrap().text_encoder_format, None);
        let text = ImageLoadOptionsJs::parse(r#"{"textFormat": "q4"}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert_eq!(
            (text.weight_format, text.text_format()),
            (WeightFormat::F16, WeightFormat::Q4)
        );
        let cpu = ImageLoadOptionsJs::parse(r#"{"device": "cpu"}"#).unwrap();
        assert_eq!(cpu.device().unwrap(), Device::Cpu);
        assert!(
            ImageLoadOptionsJs::parse(r#"{"format": "f8"}"#)
                .unwrap()
                .to_load_options()
                .is_err()
        );
    }

    #[test]
    fn encodes_png() {
        let rgba = [255u8, 0, 0, 255, 0, 255, 0, 255];
        let png = encode_png(2, 1, &rgba).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let decoder = png::Decoder::new(std::io::Cursor::new(&png));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut buf).unwrap();
        assert_eq!(buf, rgba);
        assert!(encode_png(2, 2, &rgba).is_err());
    }

    #[test]
    fn progress_events() {
        assert_eq!(
            ImageProgressJs::new(ImageProgress::Denoising { step: 1, steps: 4 }, 4),
            ImageProgressJs {
                phase: "denoising",
                step: 1,
                steps: 4
            }
        );
        assert_eq!(ImageProgressJs::new(ImageProgress::Decoding, 4).step, 4);
    }
}
