//! Loading a text-to-image pipeline natively (a `diffusers` repository:
//! `model_index.json` and its component folders), on the device asked for:
//! `auto` and `gpu` take the GPU (image models are compute-bound, so
//! `auto` uses any hardware adapter), and `auto` falls back to the CPU
//! when the GPU cannot hold the model.

use std::path::{Path, PathBuf};

use webslm_core::diffusion::MODEL_INDEX_FILE;
use webslm_core::{LocalDirSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_gpu::GpuBackend;
use webslm_models::{
    DiffusionInfo, DiffusionLoadOptions, DiffusionModel, GeneratedImage, ImageOptions,
    ImageProgress, ModelError,
};

use crate::load::{Device, LoadError, cpu_label, gpu_label, is_gpu_failure, open_gpu};

/// Whether `dir` holds a text-to-image pipeline.
pub fn is_image_pipeline(dir: &Path) -> bool {
    dir.join(MODEL_INDEX_FILE).is_file()
}

/// A loaded pipeline, on the backend it runs on.
pub enum ImageEngine {
    Cpu(Box<DiffusionModel<CpuBackend>>),
    Gpu(Box<DiffusionModel<GpuBackend>>),
}

impl ImageEngine {
    /// Static facts about the pipeline.
    pub fn info(&self) -> &DiffusionInfo {
        match self {
            Self::Cpu(m) => m.info(),
            Self::Gpu(m) => m.info(),
        }
    }

    /// Whether it runs on the GPU.
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    /// Generates an image (see [`DiffusionModel::generate`]).
    pub fn generate(
        &self,
        prompt: &str,
        options: &ImageOptions,
        progress: &mut dyn FnMut(ImageProgress) -> bool,
    ) -> Result<GeneratedImage, ModelError> {
        match self {
            Self::Cpu(m) => pollster::block_on(m.generate(prompt, options, progress)),
            Self::Gpu(m) => pollster::block_on(m.generate(prompt, options, progress)),
        }
    }
}

/// What to load and where.
#[derive(Debug, Clone)]
pub struct ImageLoadRequest {
    /// The pipeline directory (`model_index.json`).
    pub dir: PathBuf,
    /// A standalone autoencoder directory (`config.json` and
    /// `diffusion_pytorch_model.safetensors`, e.g. `madebyollin/taesd`)
    /// replacing the pipeline's decoder.
    pub decoder: Option<PathBuf>,
    /// Weight format (`None`: f16).
    pub format: Option<WeightFormat>,
    /// The text encoder's weight format (`None`: `format`).
    pub text_format: Option<WeightFormat>,
    /// Device to run on.
    pub device: Device,
}

/// A pipeline loaded by [`load_image`].
pub struct LoadedImage {
    pub engine: ImageEngine,
    /// e.g. `"gpu (Apple M5, Metal)"`.
    pub device: String,
    /// Why `auto` fell back to the CPU, if it did.
    pub note: Option<String>,
    /// The weight format it was loaded in.
    pub format: WeightFormat,
    /// The weight formats of its components.
    pub options: DiffusionLoadOptions,
}

/// Loads a pipeline (see [`ImageLoadRequest`]).
pub fn load_image(request: &ImageLoadRequest) -> Result<LoadedImage, LoadError> {
    if !is_image_pipeline(&request.dir) {
        return Err(LoadError::Model(ModelError::UnsupportedArchitecture(
            format!(
                "{} is not a text-to-image pipeline (no {MODEL_INDEX_FILE})",
                request.dir.display()
            ),
        )));
    }
    let format = request.format.unwrap_or(WeightFormat::F16);
    let options = DiffusionLoadOptions {
        weight_format: format,
        text_encoder_format: request.text_format,
    };
    let source = LocalDirSource::new(&request.dir);
    let decoder = request.decoder.as_ref().map(LocalDirSource::new);
    let load_cpu = || -> Result<ImageEngine, LoadError> {
        Ok(ImageEngine::Cpu(Box::new(pollster::block_on(
            DiffusionModel::load(&source, decoder.as_ref(), CpuBackend, &options),
        )?)))
    };
    let mut note = None;
    let gpu = match request.device {
        Device::Cpu => None,
        Device::Gpu => Some(open_gpu().map_err(LoadError::NoGpu)?),
        Device::Auto => match open_gpu() {
            Ok(gpu) => Some(gpu),
            Err(e) => {
                note = Some(format!("auto: no usable GPU ({e})"));
                None
            }
        },
    };
    let (engine, device) = match gpu {
        None => (load_cpu()?, cpu_label()),
        Some(gpu) => {
            let label = gpu_label(&gpu);
            match pollster::block_on(DiffusionModel::load(
                &source,
                decoder.as_ref(),
                gpu,
                &options,
            )) {
                Ok(model) => (ImageEngine::Gpu(Box::new(model)), label),
                Err(e) if request.device == Device::Auto && is_gpu_failure(&e) => {
                    note = Some(format!("auto: the GPU could not hold the model ({e})"));
                    (load_cpu()?, cpu_label())
                }
                Err(e) => return Err(e.into()),
            }
        }
    };
    Ok(LoadedImage {
        engine,
        device,
        note,
        format,
        options,
    })
}

/// A seed for an image when none is given: from the clock and a counter.
pub fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    // Below 2^53, so JavaScript numbers hold it exactly.
    hasher.finish() >> 11
}
