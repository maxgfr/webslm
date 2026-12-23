//! Backend-independent parts of text-to-image diffusion pipelines in the
//! Hugging Face `diffusers` layout.
//!
//! A pipeline repository holds one folder per component (`unet/`,
//! `text_encoder/`, `vae/`, `tokenizer/`, `scheduler/`) and a
//! `model_index.json` naming their classes. This module reads that layout
//! and computes everything that does not touch a backend:
//!
//! - [`PipelineIndex`], [`SchedulerConfig`]: the pipeline's files;
//! - [`Scheduler`]: the sampling schedule (Euler discrete, as in
//!   `EulerDiscreteScheduler`, and latent consistency, as in
//!   `LCMScheduler`), applied to latents on the host;
//! - [`gaussian_noise`]: seeded standard normal noise from a portable
//!   generator, identical on every target (the initial latents);
//! - [`timestep_embedding`], [`guidance_embedding`]: the sinusoidal
//!   embeddings of the UNet's timestep and of an LCM guidance scale;
//! - [`clip_tokenizer`], [`clip_input_ids`]: CLIP's byte-level BPE built
//!   from `vocab.json` and `merges.txt`, and its fixed-length prompts;
//! - [`to_rgba`]: decoded images to 8-bit RGBA pixels;
//! - [`needed_files`]: the files of a pipeline to download.

// The schedulers and embeddings follow huggingface/diffusers
// (src/diffusers/schedulers/scheduling_euler_discrete.py, scheduling_lcm.py,
// scheduling_deis_multistep.py, models/embeddings.py), licensed under
// Apache-2.0, and the CLIP tokenizer huggingface/transformers
// (models/clip/tokenization_clip.py), Apache-2.0. See THIRD_PARTY.md.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::tokenizer::Tokenizer;

/// The pipeline description at the root of a diffusers repository.
pub const MODEL_INDEX_FILE: &str = "model_index.json";

/// Prompt length of CLIP text encoders, in tokens (start and end included).
pub const CLIP_MAX_TOKENS: usize = 77;

/// Components a Stable Diffusion pipeline reads, in loading order.
pub const COMPONENTS: &[&str] = &["text_encoder", "unet", "vae"];

/// Folders of a pipeline's denoising network: a UNet (Stable Diffusion
/// and its distillations) or a transformer (Sana).
pub const DENOISERS: &[&str] = &["unet", "transformer"];

/// Small files of a pipeline, besides each component's `config.json`.
pub const PIPELINE_METADATA_FILES: &[&str] = &[
    MODEL_INDEX_FILE,
    "scheduler/scheduler_config.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "unet/config.json",
    "transformer/config.json",
    "vae/config.json",
];

/// The file name stem of a component's weights: `model` for the text
/// encoder (a `transformers` model), `diffusion_pytorch_model` otherwise.
fn weight_stem(component: &str) -> &'static str {
    if component == "text_encoder" {
        "model"
    } else {
        "diffusion_pytorch_model"
    }
}

fn component_prefix(component: &str) -> String {
    if component.is_empty() {
        String::new()
    } else {
        format!("{component}/")
    }
}

/// Weight files of a component, preferred first: the half-precision
/// variant (half the download), then the full one.
pub fn component_weight_candidates(component: &str) -> Vec<String> {
    let stem = weight_stem(component);
    let prefix = component_prefix(component);
    vec![
        format!("{prefix}{stem}.fp16.safetensors"),
        format!("{prefix}{stem}.safetensors"),
    ]
}

/// The shard index of a component split across several files
/// (`text_encoder/model.safetensors.index.json`).
pub fn component_shard_index(component: &str) -> String {
    format!(
        "{}{}.safetensors.index.json",
        component_prefix(component),
        weight_stem(component)
    )
}

/// Whether `file` is a shard of `component`'s weights:
/// `{component}/{stem}-00001-of-00002.safetensors`.
pub fn is_component_shard(component: &str, file: &str) -> bool {
    let prefix = format!("{}{}-", component_prefix(component), weight_stem(component));
    file.strip_prefix(&prefix)
        .and_then(|rest| rest.strip_suffix(".safetensors"))
        .and_then(|rest| rest.split_once("-of-"))
        .is_some_and(|(i, n)| {
            !i.is_empty()
                && !n.is_empty()
                && i.bytes().all(|b| b.is_ascii_digit())
                && n.bytes().all(|b| b.is_ascii_digit())
        })
}

/// The weight files of `component` among `available`: its single file
/// ([`component_weight_candidates`], half precision first), else, next to
/// its shard index, every shard. `None` when there is neither.
pub fn component_weight_files(component: &str, available: &[String]) -> Option<Vec<String>> {
    let has = |name: &str| available.iter().any(|f| f == name);
    if let Some(file) = component_weight_candidates(component)
        .into_iter()
        .find(|f| has(f))
    {
        return Some(vec![file]);
    }
    if !has(&component_shard_index(component)) {
        return None;
    }
    let mut shards: Vec<String> = available
        .iter()
        .filter(|f| is_component_shard(component, f))
        .cloned()
        .collect();
    shards.sort();
    (!shards.is_empty()).then_some(shards)
}

/// The files to download from a repository whose files are `available`:
/// `None` when it is not a diffusers pipeline or component. A pipeline
/// (`model_index.json`) needs its metadata and the weights of its text
/// encoder, its denoiser (`unet/` or `transformer/`) and its autoencoder
/// ([`component_weight_files`]); a standalone component (an autoencoder
/// such as `madebyollin/taesd`: a `config.json` naming a diffusers class
/// and `diffusion_pytorch_model.safetensors`) its config and weights.
/// Returns `(metadata, weights)`.
pub fn needed_files(available: &[String]) -> Option<Result<(Vec<String>, Vec<String>)>> {
    let has = |name: &str| available.iter().any(|f| f == name);
    if has(MODEL_INDEX_FILE) {
        let metadata = PIPELINE_METADATA_FILES
            .iter()
            .filter(|f| has(f))
            .map(|f| (*f).to_owned())
            .collect();
        let missing = |component: &str| Error::NoWeights {
            looked_for: component_weight_candidates(component).join(", "),
        };
        let mut weights = Vec::new();
        match component_weight_files("text_encoder", available) {
            Some(files) => weights.extend(files),
            None => return Some(Err(missing("text_encoder"))),
        }
        match DENOISERS
            .iter()
            .find_map(|d| component_weight_files(d, available))
        {
            Some(files) => weights.extend(files),
            None => {
                return Some(Err(Error::NoWeights {
                    looked_for: DENOISERS
                        .iter()
                        .flat_map(|d| component_weight_candidates(d))
                        .collect::<Vec<_>>()
                        .join(", "),
                }));
            }
        }
        match component_weight_files("vae", available) {
            Some(files) => weights.extend(files),
            None => return Some(Err(missing("vae"))),
        }
        return Some(Ok((metadata, weights)));
    }
    if has("config.json") && !has("tokenizer.json") {
        let weights = component_weight_candidates("")
            .into_iter()
            .find(|f| has(f))?;
        return Some(Ok((vec!["config.json".to_owned()], vec![weights])));
    }
    None
}

/// `model_index.json`: the pipeline class and its components' classes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineIndex {
    /// e.g. `"StableDiffusionPipeline"`.
    pub class_name: String,
    /// Component name to `(library, class)`, e.g. `"unet"` to
    /// `("diffusers", "UNet2DConditionModel")`.
    pub components: BTreeMap<String, (String, String)>,
}

impl PipelineIndex {
    /// Parses `model_index.json`.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let invalid = |reason: String| Error::InvalidFile {
            file: MODEL_INDEX_FILE.to_owned(),
            reason,
        };
        let value: Value = serde_json::from_slice(bytes).map_err(|e| invalid(e.to_string()))?;
        let object = value
            .as_object()
            .ok_or_else(|| invalid("not an object".to_owned()))?;
        let class_name = object
            .get("_class_name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("no `_class_name`".to_owned()))?
            .to_owned();
        let components = object
            .iter()
            .filter(|(k, _)| !k.starts_with('_'))
            .filter_map(|(k, v)| match v.as_array().map(Vec::as_slice) {
                Some([Value::String(lib), Value::String(class)]) => {
                    Some((k.clone(), (lib.clone(), class.clone())))
                }
                _ => None,
            })
            .collect();
        Ok(Self {
            class_name,
            components,
        })
    }

    /// The class of `component`, if the pipeline has it.
    pub fn class_of(&self, component: &str) -> Option<&str> {
        self.components.get(component).map(|(_, c)| c.as_str())
    }
}

/// The `_class_name` of a component's `config.json`.
pub fn component_class(config: &Value) -> Option<&str> {
    config.get("_class_name").and_then(Value::as_str)
}

fn default_train_timesteps() -> usize {
    1000
}
fn default_beta_start() -> f64 {
    0.00085
}
fn default_beta_end() -> f64 {
    0.012
}
fn default_beta_schedule() -> String {
    "scaled_linear".to_owned()
}
fn default_prediction() -> String {
    "epsilon".to_owned()
}
fn default_spacing() -> String {
    "leading".to_owned()
}
fn default_original_steps() -> usize {
    50
}
fn default_solver_order() -> usize {
    2
}
fn default_true() -> bool {
    true
}
fn default_timestep_scaling() -> f64 {
    10.0
}

/// Most training timesteps of a scheduler (models have 1000), so that a
/// corrupt count cannot exhaust memory.
const MAX_TRAIN_TIMESTEPS: usize = 1 << 20;

/// `scheduler/scheduler_config.json` (the fields the schedulers read).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SchedulerConfig {
    /// e.g. `"EulerDiscreteScheduler"`.
    #[serde(rename = "_class_name", default)]
    pub class_name: String,
    #[serde(default = "default_train_timesteps")]
    pub num_train_timesteps: usize,
    #[serde(default = "default_beta_start")]
    pub beta_start: f64,
    #[serde(default = "default_beta_end")]
    pub beta_end: f64,
    /// `"scaled_linear"` or `"linear"`.
    #[serde(default = "default_beta_schedule")]
    pub beta_schedule: String,
    /// `"epsilon"`, `"v_prediction"` or `"sample"`.
    #[serde(default = "default_prediction")]
    pub prediction_type: String,
    /// `"leading"`, `"linspace"` or `"trailing"`.
    #[serde(default = "default_spacing")]
    pub timestep_spacing: String,
    #[serde(default)]
    pub steps_offset: usize,
    /// `LCMScheduler`: the teacher's step count.
    #[serde(default = "default_original_steps")]
    pub original_inference_steps: usize,
    /// `LCMScheduler`: multiplier of the timestep in the boundary
    /// condition.
    #[serde(default = "default_timestep_scaling")]
    pub timestep_scaling: f64,
    /// `LCMScheduler`: the final step's previous ᾱ is 1 (else ᾱ₀).
    #[serde(default)]
    pub set_alpha_to_one: bool,
    /// Karras sigmas are not implemented (refused).
    #[serde(default)]
    pub use_karras_sigmas: bool,
    /// `DEISMultistepScheduler`: the order of the multistep solver (1 to
    /// 3).
    #[serde(default = "default_solver_order")]
    pub solver_order: usize,
    /// `DEISMultistepScheduler`: lower the order on the last steps of a
    /// schedule shorter than 15 steps.
    #[serde(default = "default_true")]
    pub lower_order_final: bool,
}

impl SchedulerConfig {
    /// Parses `scheduler_config.json`.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes).map_err(|e| Error::InvalidFile {
            file: "scheduler/scheduler_config.json".to_owned(),
            reason: e.to_string(),
        })
    }

    /// `ᾱ_t`, the cumulative product of `1 - β`, in f32 like `diffusers`.
    pub fn alphas_cumprod(&self) -> Result<Vec<f32>> {
        let n = self.num_train_timesteps;
        if !(2..=MAX_TRAIN_TIMESTEPS).contains(&n) {
            return Err(Error::Unsupported(format!("{n} training timesteps")));
        }
        for beta in [self.beta_start, self.beta_end] {
            if !(beta > 0.0 && beta < 1.0) {
                return Err(Error::Unsupported(format!(
                    "a noise schedule from beta {} to {}",
                    self.beta_start, self.beta_end
                )));
            }
        }
        let betas: Vec<f32> = match self.beta_schedule.as_str() {
            // torch.linspace(start ** 0.5, end ** 0.5, n, dtype=float32) ** 2
            "scaled_linear" => linspace_f32(self.beta_start.sqrt(), self.beta_end.sqrt(), n)
                .into_iter()
                .map(|b| b * b)
                .collect(),
            "linear" => linspace_f32(self.beta_start, self.beta_end, n),
            other => {
                return Err(Error::Unsupported(format!("beta schedule `{other}`")));
            }
        };
        let mut product = 1f32;
        Ok(betas
            .iter()
            .map(|b| {
                product *= 1.0 - b;
                product
            })
            .collect())
    }
}

/// `torch.linspace(start, end, n)` in f32: `start + i * step` for the
/// first half and `end - (n - 1 - i) * step` for the second, the step
/// computed in f32.
fn linspace_f32(start: f64, end: f64, n: usize) -> Vec<f32> {
    let (start, end) = (start as f32, end as f32);
    let step = (end - start) / (n - 1) as f32;
    let half = n / 2;
    (0..n)
        .map(|i| {
            if i < half {
                start + step * i as f32
            } else {
                end - step * (n - 1 - i) as f32
            }
        })
        .collect()
}

/// What the denoising network predicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prediction {
    /// The added noise ε.
    Epsilon,
    /// The velocity `v = √ᾱ ε - √(1 - ᾱ) x₀`.
    VPrediction,
    /// The clean sample x₀.
    Sample,
}

impl Prediction {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "epsilon" => Ok(Self::Epsilon),
            "v_prediction" => Ok(Self::VPrediction),
            "sample" => Ok(Self::Sample),
            other => Err(Error::Unsupported(format!("prediction type `{other}`"))),
        }
    }
}

/// The sampling algorithm.
#[derive(Debug, Clone, PartialEq)]
enum Kind {
    /// `EulerDiscreteScheduler`: `sigmas` has one more entry (0) than the
    /// timesteps.
    Euler { sigmas: Vec<f32> },
    /// `LCMScheduler`.
    Lcm {
        alphas_cumprod: Vec<f32>,
        final_alpha: f32,
        timestep_scaling: f32,
    },
    /// `DEISMultistepScheduler` (log-rho DEIS): `sigmas` has one more entry
    /// (σ at training timestep 0) than the timesteps; `history` holds the
    /// last converted outputs, oldest first.
    Deis {
        sigmas: Vec<f32>,
        order: usize,
        lower_order_final: bool,
        history: Vec<Vec<f32>>,
    },
}

/// A sampling schedule for a number of steps. Latents are updated on the
/// host, in f32, in the order `diffusers` computes them.
#[derive(Debug, Clone, PartialEq)]
pub struct Scheduler {
    timesteps: Vec<f32>,
    prediction: Prediction,
    init_sigma: f32,
    kind: Kind,
}

impl Scheduler {
    /// The schedule of `config` for `steps` denoising steps, by
    /// `config.class_name`: `LCMScheduler`, `DEISMultistepScheduler`, and
    /// the Euler discrete sampler for every other class (what few-step
    /// distilled models ship with). Like `diffusers`, a pipeline sets the
    /// class from `model_index.json`, which may differ from the config's.
    pub fn new(config: &SchedulerConfig, steps: usize) -> Result<Self> {
        let n = config.num_train_timesteps;
        if steps == 0 || steps > n {
            return Err(Error::Unsupported(format!(
                "{steps} steps (1 to {n} are possible)"
            )));
        }
        if config.steps_offset > n {
            return Err(Error::Unsupported(format!(
                "a steps_offset of {} for {n} training timesteps",
                config.steps_offset
            )));
        }
        if config.use_karras_sigmas {
            return Err(Error::Unsupported("Karras sigmas".to_owned()));
        }
        let prediction = Prediction::parse(&config.prediction_type)?;
        let alphas_cumprod = config.alphas_cumprod()?;
        if config.class_name == "LCMScheduler" {
            let original = config.original_inference_steps.clamp(1, n);
            let k = n / original;
            // Every k-th training timestep, last first, then `steps` of
            // them evenly spaced (`np.linspace(0, len, steps, endpoint=False)`
            // floored).
            let origin: Vec<usize> = (1..=original).rev().map(|i| i * k - 1).collect();
            if steps > origin.len() {
                return Err(Error::Unsupported(format!(
                    "{steps} steps for a model distilled from {original}"
                )));
            }
            let timesteps = (0..steps)
                .map(|i| origin[(i * origin.len()) / steps] as f32)
                .collect();
            let final_alpha = if config.set_alpha_to_one {
                1.0
            } else {
                alphas_cumprod[0]
            };
            return Ok(Self {
                timesteps,
                prediction,
                init_sigma: 1.0,
                kind: Kind::Lcm {
                    alphas_cumprod,
                    final_alpha,
                    timestep_scaling: config.timestep_scaling as f32,
                },
            });
        }
        let deis = config.class_name == "DEISMultistepScheduler";
        if deis && !(1..=3).contains(&config.solver_order) {
            return Err(Error::Unsupported(format!(
                "DEIS solver order {}",
                config.solver_order
            )));
        }
        let timesteps: Vec<f64> = match config.timestep_spacing.as_str() {
            // DEIS: np.linspace(0, n - 1, steps + 1).round()[::-1][:-1]
            "linspace" if deis => (1..=steps)
                .rev()
                .map(|i| ((n - 1) as f64 * i as f64 / steps as f64).round_ties_even())
                .collect(),
            // DEIS: np.arange(0, steps + 1) * (n // (steps + 1)), reversed,
            // without the last, + offset
            "leading" if deis => {
                let ratio = n / (steps + 1);
                (1..=steps)
                    .rev()
                    .map(|i| (i * ratio + config.steps_offset) as f64)
                    .collect()
            }
            // np.linspace(0, n - 1, steps)[::-1]
            "linspace" => (0..steps)
                .rev()
                .map(|i| {
                    if steps == 1 {
                        0.0
                    } else {
                        (n - 1) as f64 * i as f64 / (steps - 1) as f64
                    }
                })
                .collect(),
            // np.arange(0, steps) * (n // steps), reversed, + offset
            "leading" => {
                let ratio = n / steps;
                (0..steps)
                    .rev()
                    .map(|i| (i * ratio + config.steps_offset) as f64)
                    .collect()
            }
            // np.arange(n, 0, -n / steps).round() - 1
            "trailing" => {
                let ratio = n as f64 / steps as f64;
                (0..steps)
                    .map(|i| (n as f64 - i as f64 * ratio).round_ties_even() - 1.0)
                    .collect()
            }
            other => {
                return Err(Error::Unsupported(format!("timestep spacing `{other}`")));
            }
        };
        // σ of every training timestep in f32, then interpolated at the
        // (possibly fractional) timesteps in f64 like `np.interp`.
        let train_sigmas: Vec<f32> = alphas_cumprod
            .iter()
            .map(|&a| ((1.0 - a) / a).sqrt())
            .collect();
        let mut sigmas: Vec<f32> = timesteps
            .iter()
            .map(|&t| {
                let t = t.clamp(0.0, (n - 1) as f64);
                let lo = t.floor() as usize;
                let hi = (lo + 1).min(n - 1);
                let frac = t - lo as f64;
                let (a, b) = (f64::from(train_sigmas[lo]), f64::from(train_sigmas[hi]));
                (a + (b - a) * frac) as f32
            })
            .collect();
        if deis {
            // The multistep updates divide by the differences between the
            // logarithms of consecutive σ.
            if sigmas.windows(2).any(|w| w[0] <= w[1]) {
                return Err(Error::Unsupported(format!(
                    "{steps} DEIS steps over {n} training timesteps: some fall on the same one"
                )));
            }
            // The last σ is the one of training timestep 0, and the latents
            // start as unit noise (variance-preserving inputs).
            sigmas.push(train_sigmas[0]);
            return Ok(Self {
                timesteps: timesteps.iter().map(|&t| t as f32).collect(),
                prediction,
                init_sigma: 1.0,
                kind: Kind::Deis {
                    sigmas,
                    order: config.solver_order,
                    lower_order_final: config.lower_order_final,
                    history: Vec::new(),
                },
            });
        }
        sigmas.push(0.0);
        let max = sigmas.iter().fold(0f32, |a, &b| a.max(b));
        let init_sigma = match config.timestep_spacing.as_str() {
            "linspace" | "trailing" => max,
            _ => (max * max + 1.0).sqrt(),
        };
        Ok(Self {
            timesteps: timesteps.iter().map(|&t| t as f32).collect(),
            prediction,
            init_sigma,
            kind: Kind::Euler { sigmas },
        })
    }

    /// The timesteps the network is called at, in order.
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Number of steps.
    pub fn len(&self) -> usize {
        self.timesteps.len()
    }

    /// Whether there is no step (never for a built schedule).
    pub fn is_empty(&self) -> bool {
        self.timesteps.is_empty()
    }

    /// What the network predicts.
    pub fn prediction(&self) -> Prediction {
        self.prediction
    }

    /// The standard deviation of the initial latents: unit noise is
    /// multiplied by it.
    pub fn init_noise_sigma(&self) -> f32 {
        self.init_sigma
    }

    /// The factor applied to the latents before the network at `step`
    /// (`1 / √(σ² + 1)` for Euler, 1 for LCM and DEIS).
    pub fn input_scale(&self, step: usize) -> f32 {
        match &self.kind {
            Kind::Euler { sigmas } => {
                let s = sigmas[step];
                1.0 / (s * s + 1.0).sqrt()
            }
            Kind::Lcm { .. } | Kind::Deis { .. } => 1.0,
        }
    }

    /// Whether [`Scheduler::step`] at `step` needs fresh noise (LCM, every
    /// step but the last).
    pub fn needs_noise(&self, step: usize) -> bool {
        matches!(self.kind, Kind::Lcm { .. }) && step + 1 < self.timesteps.len()
    }

    /// Advances `sample` (the latents) by one step given the network's
    /// output at `step`; `noise` (same length, standard normal) is used
    /// when [`Scheduler::needs_noise`] says so. Steps must be taken in
    /// order (multistep solvers keep the previous outputs).
    pub fn step(
        &mut self,
        step: usize,
        output: &[f32],
        sample: &mut [f32],
        noise: Option<&[f32]>,
    ) -> Result<()> {
        if output.len() != sample.len() || step >= self.timesteps.len() {
            return Err(Error::Unsupported(format!(
                "scheduler step {step} with {} outputs for {} latents",
                output.len(),
                sample.len()
            )));
        }
        let steps = self.timesteps.len();
        let needs_noise = self.needs_noise(step);
        match &mut self.kind {
            Kind::Deis {
                sigmas,
                order,
                lower_order_final,
                history,
            } => {
                deis_step(
                    self.prediction,
                    sigmas,
                    *order,
                    *lower_order_final,
                    history,
                    step,
                    steps,
                    output,
                    sample,
                );
            }
            Kind::Euler { sigmas } => {
                let (sigma, next) = (sigmas[step], sigmas[step + 1]);
                let dt = next - sigma;
                for (x, &e) in sample.iter_mut().zip(output) {
                    let x0 = match self.prediction {
                        Prediction::Epsilon => *x - sigma * e,
                        Prediction::VPrediction => {
                            let s2 = sigma * sigma + 1.0;
                            e * (-sigma / s2.sqrt()) + *x / s2
                        }
                        Prediction::Sample => e,
                    };
                    let derivative = (*x - x0) / sigma;
                    *x += derivative * dt;
                }
            }
            Kind::Lcm {
                alphas_cumprod,
                final_alpha,
                timestep_scaling,
            } => {
                let t = self.timesteps[step];
                let alpha = alphas_cumprod[t as usize];
                let alpha_prev = match self.timesteps.get(step + 1) {
                    Some(&prev) => alphas_cumprod[prev as usize],
                    None => *final_alpha,
                };
                let (beta, beta_prev) = (1.0 - alpha, 1.0 - alpha_prev);
                // Boundary condition scalings, σ_data = 0.5.
                let scaled = t * *timestep_scaling;
                let c_skip = 0.25 / (scaled * scaled + 0.25);
                let c_out = scaled / (scaled * scaled + 0.25).sqrt();
                let noise = if needs_noise {
                    match noise {
                        Some(n) if n.len() == sample.len() => Some(n),
                        _ => {
                            return Err(Error::Unsupported(
                                "an LCM step without its noise".to_owned(),
                            ));
                        }
                    }
                } else {
                    None
                };
                for (i, (x, &e)) in sample.iter_mut().zip(output).enumerate() {
                    let x0 = match self.prediction {
                        Prediction::Epsilon => (*x - beta.sqrt() * e) / alpha.sqrt(),
                        Prediction::VPrediction => alpha.sqrt() * *x - beta.sqrt() * e,
                        Prediction::Sample => e,
                    };
                    let denoised = c_out * x0 + c_skip * *x;
                    *x = match noise {
                        Some(n) => alpha_prev.sqrt() * denoised + beta_prev.sqrt() * n[i],
                        None => denoised,
                    };
                }
            }
        }
        Ok(())
    }
}

/// `(α_t, σ_t)` of the variance-preserving process at Karras σ.
fn vp_alpha_sigma(sigma: f32) -> (f32, f32) {
    let alpha = 1.0 / (sigma * sigma + 1.0).sqrt();
    (alpha, sigma * alpha)
}

/// One step of `DEISMultistepScheduler` (log-rho, data prediction turned
/// back into noise), in f32 in `diffusers`' order. The order is 1 for the
/// first step, then grows to `order`; with `lower_order_final` and fewer
/// than 15 steps, the last two steps use orders 1 and at most 2.
#[allow(clippy::too_many_arguments)]
fn deis_step(
    prediction: Prediction,
    sigmas: &[f32],
    order: usize,
    lower_order_final: bool,
    history: &mut Vec<Vec<f32>>,
    step: usize,
    steps: usize,
    output: &[f32],
    sample: &mut [f32],
) {
    if step == 0 {
        history.clear();
    }
    let (alpha_s0, sigma_s0) = vp_alpha_sigma(sigmas[step]);
    // convert_model_output: x0, then the noise it implies.
    let converted: Vec<f32> = sample
        .iter()
        .zip(output)
        .map(|(&x, &e)| {
            let x0 = match prediction {
                Prediction::Epsilon => (x - sigma_s0 * e) / alpha_s0,
                Prediction::Sample => e,
                Prediction::VPrediction => alpha_s0 * x - sigma_s0 * e,
            };
            (x - alpha_s0 * x0) / sigma_s0
        })
        .collect();
    let lower = lower_order_final && steps < 15;
    let previous = history.len();
    history.push(converted);
    if history.len() > order {
        history.remove(0);
    }
    let this_order = if order == 1 || previous < 1 || (lower && step + 1 == steps) {
        1
    } else if order == 2 || previous < 2 || (lower && step + 2 == steps) {
        2
    } else {
        3
    };
    let (alpha_t, sigma_t) = vp_alpha_sigma(sigmas[step + 1]);
    let m = |back: usize| &history[history.len() - 1 - back];
    match this_order {
        1 => {
            let lambda_t = alpha_t.ln() - sigma_t.ln();
            let lambda_s = alpha_s0.ln() - sigma_s0.ln();
            let h = lambda_t - lambda_s;
            let ratio = alpha_t / alpha_s0;
            let coef = sigma_t * (h.exp() - 1.0);
            for (x, &e) in sample.iter_mut().zip(m(0)) {
                *x = ratio * *x - coef * e;
            }
        }
        2 => {
            let (alpha_s1, sigma_s1) = vp_alpha_sigma(sigmas[step - 1]);
            let (rt, r0, r1) = (sigma_t / alpha_t, sigma_s0 / alpha_s0, sigma_s1 / alpha_s1);
            let ind = |t: f32, b: f32, c: f32| t * (-c.ln() + t.ln() - 1.0) / (b.ln() - c.ln());
            let coef1 = ind(rt, r0, r1) - ind(r0, r0, r1);
            let coef2 = ind(rt, r1, r0) - ind(r0, r1, r0);
            let (m0, m1) = (m(0), m(1));
            for (i, x) in sample.iter_mut().enumerate() {
                *x = alpha_t * (*x / alpha_s0 + coef1 * m0[i] + coef2 * m1[i]);
            }
        }
        _ => {
            let (alpha_s1, sigma_s1) = vp_alpha_sigma(sigmas[step - 1]);
            let (alpha_s2, sigma_s2) = vp_alpha_sigma(sigmas[step - 2]);
            let (rt, r0, r1, r2) = (
                sigma_t / alpha_t,
                sigma_s0 / alpha_s0,
                sigma_s1 / alpha_s1,
                sigma_s2 / alpha_s2,
            );
            let ind = |t: f32, b: f32, c: f32, d: f32| {
                let (lt, lb, lc, ld) = (t.ln(), b.ln(), c.ln(), d.ln());
                let numerator =
                    t * (lc * (ld - lt + 1.0) - ld * lt + ld + lt * lt - 2.0 * lt + 2.0);
                numerator / ((lb - lc) * (lb - ld))
            };
            let coef1 = ind(rt, r0, r1, r2) - ind(r0, r0, r1, r2);
            let coef2 = ind(rt, r1, r2, r0) - ind(r0, r1, r2, r0);
            let coef3 = ind(rt, r2, r0, r1) - ind(r0, r2, r0, r1);
            let (m0, m1, m2) = (m(0), m(1), m(2));
            for (i, x) in sample.iter_mut().enumerate() {
                *x = alpha_t * (*x / alpha_s0 + coef1 * m0[i] + coef2 * m1[i] + coef3 * m2[i]);
            }
        }
    }
}

/// splitmix64: a 64-bit state advanced by a constant, then mixed.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `n` standard normal values drawn from `seed`, identical on every target:
/// splitmix64 integers, two per pair of values, turned into normals by the
/// Box-Muller transform in f64 (`libm`), rounded to f32. With `u = ((a >>
/// 11) + 1) / 2⁵³` and `v = (b >> 11) / 2⁵³`, the pair is `r cos(2πv)`,
/// `r sin(2πv)` with `r = √(-2 ln u)`.
///
/// Image latents are drawn in `[channels, height, width]` order (PyTorch's
/// `NCHW` layout without the batch), which is how the fixture script feeds
/// the same latents to `diffusers`.
pub fn gaussian_noise(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let a = splitmix64(&mut state);
        let b = splitmix64(&mut state);
        let u = ((a >> 11) + 1) as f64 / (1u64 << 53) as f64;
        let v = (b >> 11) as f64 / (1u64 << 53) as f64;
        let r = libm::sqrt(-2.0 * libm::log(u));
        let (s, c) = libm::sincos(2.0 * std::f64::consts::PI * v);
        out.push((r * c) as f32);
        out.push((r * s) as f32);
    }
    out.truncate(n);
    out
}

/// The sinusoidal embedding of timestep `t` (`diffusers`'
/// `get_timestep_embedding`, in f32): frequencies `exp(-ln(10000) i /
/// (half - shift))` for `i < half = dim / 2`, then `[sin, cos]` of `t ·
/// freq`, or `[cos, sin]` with `flip_sin_to_cos`; an odd `dim` ends with a
/// zero.
pub fn timestep_embedding(t: f32, dim: usize, flip_sin_to_cos: bool, freq_shift: f32) -> Vec<f32> {
    let half = dim / 2;
    let ln = -(10000f32.ln());
    let mut sin = Vec::with_capacity(half);
    let mut cos = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = ln * i as f32 / (half as f32 - freq_shift);
        let arg = t * libm::expf(exponent);
        sin.push(libm::sinf(arg));
        cos.push(libm::cosf(arg));
    }
    let mut out = if flip_sin_to_cos {
        [cos, sin].concat()
    } else {
        [sin, cos].concat()
    };
    out.resize(dim, 0.0);
    out
}

/// The embedding of a guidance scale `w` for latent consistency models
/// (`get_guidance_scale_embedding`): `(w - 1) · 1000` embedded with
/// frequencies `exp(-ln(10000) i / (half - 1))`, `[sin, cos]`.
pub fn guidance_embedding(w: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let w = (w - 1.0) * 1000.0;
    let step = 10000f32.ln() / (half as f32 - 1.0).max(1.0);
    let mut sin = Vec::with_capacity(half);
    let mut cos = Vec::with_capacity(half);
    for i in 0..half {
        let arg = w * libm::expf(i as f32 * -step);
        sin.push(libm::sinf(arg));
        cos.push(libm::cosf(arg));
    }
    let mut out = [sin, cos].concat();
    out.resize(dim, 0.0);
    out
}

/// The first angle of Sana-Sprint's TrigFlow schedule (`SCMScheduler`'s
/// `max_timesteps`, about π/2: pure noise). The pipeline's rounded value,
/// not `FRAC_PI_2`, so that the angles match it.
#[allow(clippy::approx_constant)]
pub const SCM_MAX_TIMESTEP: f32 = 1.57080;

/// The middle angle of a two-step TrigFlow schedule
/// (`intermediate_timesteps`).
pub const SCM_INTERMEDIATE_TIMESTEP: f32 = 1.3;

/// The angles `t` of `SCMScheduler` for `steps` steps: `steps + 1` values
/// from [`SCM_MAX_TIMESTEP`] down to 0, `[max, 1.3, 0]` for two steps (the
/// pipeline's default) and `torch.linspace(max, 0, steps + 1)` otherwise.
/// Step `i` runs the network at `t[i]` and moves the sample to `t[i + 1]`.
pub fn scm_timesteps(steps: usize) -> Vec<f32> {
    if steps == 2 {
        return vec![SCM_MAX_TIMESTEP, SCM_INTERMEDIATE_TIMESTEP, 0.0];
    }
    linspace_f32(f64::from(SCM_MAX_TIMESTEP), 0.0, steps + 1)
}

/// The network's time input at angle `t` (`SanaSprintPipeline`): `sin t /
/// (sin t + cos t)`, in `[0, 1]`.
pub fn scm_network_time(t: f32) -> f32 {
    let (s, c) = scm_sin_cos(t);
    s / (c + s)
}

/// `(sin t, cos t)` with the same rounding on every target (`libm`).
pub fn scm_sin_cos(t: f32) -> (f32, f32) {
    (libm::sinf(t), libm::cosf(t))
}

/// The instruction `SanaSprintPipeline` puts before every prompt
/// (`complex_human_instruction`), one line per entry, joined with `\n`.
pub const SANA_INSTRUCTION: &[&str] = &[
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:",
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
    "User Prompt: ",
];

/// Prompt length the Sana transformer reads, in tokens
/// (`max_sequence_length`).
pub const SANA_MAX_TOKENS: usize = 300;

/// A prompt as Sana's text encoder and transformer read it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanaPrompt {
    /// The text encoder's input: the instruction and the prompt, start
    /// token first, truncated to the padded length (the padding itself is
    /// left out: a causal encoder's real tokens never see it).
    pub ids: Vec<u32>,
    /// The rows of the text encoder's output the transformer attends to:
    /// the start token, then the last `SANA_MAX_TOKENS - 1` positions of
    /// the padded sequence that hold tokens (padding is masked out).
    pub rows: Vec<usize>,
}

/// Encodes `prompt` like `SanaSprintPipeline.encode_prompt` with its
/// default instruction: lowercased and trimmed, put after the instruction,
/// tokenized with the start token and truncated to `instruction tokens +
/// SANA_MAX_TOKENS - 2`; the transformer reads row 0 and the last
/// `SANA_MAX_TOKENS - 1` positions of that length (`select_index`), of
/// which the ones past the prompt are padding and dropped.
pub fn sana_prompt(tokenizer: &Tokenizer, prompt: &str) -> Result<SanaPrompt> {
    let instruction = SANA_INSTRUCTION.join("\n");
    let instruction_tokens = tokenizer.encode(&instruction, true)?.len();
    let total = instruction_tokens + SANA_MAX_TOKENS - 2;
    let text = format!("{instruction}{}", prompt.to_lowercase().trim());
    let mut ids = tokenizer.encode(&text, true)?;
    ids.truncate(total);
    // `[0] + list(range(-(max - 1), 0))` over the padded length, real tokens
    // only.
    let first = total + 1 - SANA_MAX_TOKENS;
    let rows = std::iter::once(0)
        .chain(first..total)
        .filter(|&r| r < ids.len())
        .collect();
    Ok(SanaPrompt { ids, rows })
}

/// Pre-tokenization of CLIP's tokenizer: special tokens, English
/// contractions, letter runs, single digits and other symbol runs.
const CLIP_PATTERN: &str =
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+";

/// Merges CLIP's BPE keeps: `49152 - 256 - 2` (`CLIPTokenizer` reads the
/// first ones of `merges.txt`).
const CLIP_MERGES: usize = 49152 - 256 - 2;

/// CLIP's tokenizer (`CLIPTokenizer`) from `vocab.json` and `merges.txt`:
/// NFC, whitespace runs to one space, lowercase; the CLIP pattern; byte-level
/// BPE with `</w>` ending each word; `<|startoftext|>` and `<|endoftext|>`
/// around the prompt.
pub fn clip_tokenizer(vocab: &[u8], merges: &[u8]) -> Result<Tokenizer> {
    let tokenizer_error = |e: String| Error::Tokenizer(e);
    let vocab: Value =
        serde_json::from_slice(vocab).map_err(|e| tokenizer_error(format!("vocab.json: {e}")))?;
    let id = |token: &str| {
        vocab
            .get(token)
            .and_then(Value::as_u64)
            .ok_or_else(|| tokenizer_error(format!("vocab.json has no `{token}`")))
    };
    let (bos, eos) = (id("<|startoftext|>")?, id("<|endoftext|>")?);
    let merges = std::str::from_utf8(merges)
        .map_err(|e| tokenizer_error(format!("merges.txt: {e}")))?
        .lines()
        .filter(|l| !l.starts_with("#version") && !l.trim().is_empty())
        .take(CLIP_MERGES)
        .collect::<Vec<_>>();
    let added = |id: u64, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": true, "special": true})
    };
    let spec = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [added(bos, "<|startoftext|>"), added(eos, "<|endoftext|>")],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "NFC"},
            {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
            {"type": "Lowercase"}
        ]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": CLIP_PATTERN}, "behavior": "Removed", "invert": true},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        ]},
        "post_processor": {"type": "RobertaProcessing", "sep": ["<|endoftext|>", eos],
            "cls": ["<|startoftext|>", bos], "trim_offsets": false, "add_prefix_space": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": "<|endoftext|>",
            "continuing_subword_prefix": "", "end_of_word_suffix": "</w>", "fuse_unk": false,
            "byte_fallback": false, "vocab": vocab, "merges": merges}
    });
    let bytes = serde_json::to_vec(&spec).map_err(|e| tokenizer_error(e.to_string()))?;
    Tokenizer::from_bytes(&bytes)
}

/// The padding token of a CLIP tokenizer, from `tokenizer_config.json` or
/// `special_tokens_map.json` (a string or an object with `content`):
/// `<|endoftext|>` for Stable Diffusion 1.x, `!` for 2.x.
pub fn clip_pad_token(config: &Value) -> Option<String> {
    match config.get("pad_token")? {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("content")?.as_str().map(str::to_owned),
        _ => None,
    }
}

/// The ids a CLIP text encoder reads for `prompt`: start token, the
/// prompt's tokens truncated to `max_len - 2`, end token, then `pad_id`
/// up to `max_len` (`padding="max_length", truncation=True`).
pub fn clip_input_ids(
    tokenizer: &Tokenizer,
    prompt: &str,
    max_len: usize,
    pad_id: u32,
) -> Result<Vec<u32>> {
    let mut ids = tokenizer.encode(prompt, true)?;
    if ids.len() > max_len && max_len >= 2 {
        let eos = ids[ids.len() - 1];
        ids.truncate(max_len - 1);
        ids.push(eos);
    }
    ids.resize(max_len, pad_id);
    Ok(ids)
}

/// `tanh(x / 3) · 3` of every latent, the input clamp of TAESD's decoder
/// (`DecoderTiny`), with `libm`'s f32 `tanh`.
pub fn tiny_decoder_clamp(values: &mut [f32]) {
    for v in values {
        *v = libm::tanhf(*v / 3.0) * 3.0;
    }
}

/// An image decoded by an autoencoder, `[height * width, 3]` channels last
/// with values in `[-1, 1]`, as 8-bit RGBA (`(x / 2 + 0.5)` clamped to `[0,
/// 1]`, times 255, rounded half to even like NumPy; alpha 255).
pub fn to_rgba(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 3 * 4);
    for px in values.as_chunks::<3>().0 {
        for &v in px {
            let unit = (v / 2.0 + 0.5).clamp(0.0, 1.0);
            out.push((unit * 255.0).round_ties_even() as u8);
        }
        out.push(255);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(json: &str) -> SchedulerConfig {
        SchedulerConfig::parse(json.as_bytes()).unwrap()
    }

    #[test]
    fn euler_trailing_one_step_lands_on_the_prediction() {
        let c = config(
            r#"{"_class_name": "EulerDiscreteScheduler", "timestep_spacing": "trailing",
                "beta_schedule": "scaled_linear", "beta_start": 0.00085, "beta_end": 0.012}"#,
        );
        let mut s = Scheduler::new(&c, 1).unwrap();
        assert_eq!(s.timesteps(), [999.0]);
        // σ at t = 999 for the scaled linear schedule, ~14.6.
        let sigma = s.init_noise_sigma();
        assert!((sigma - 14.6146).abs() < 1e-3, "{sigma}");
        assert!((s.input_scale(0) - 1.0 / (sigma * sigma + 1.0).sqrt()).abs() < 1e-7);
        // One step from x with prediction ε gives x - σ ε.
        let mut x = vec![2.0, -1.0];
        s.step(0, &[0.1, 0.2], &mut x, None).unwrap();
        assert!((x[0] - (2.0 - sigma * 0.1)).abs() < 1e-5);
        assert!((x[1] - (-1.0 - sigma * 0.2)).abs() < 1e-5);
    }

    #[test]
    fn timestep_spacings_match_diffusers() {
        let mut c = config(r#"{"timestep_spacing": "trailing"}"#);
        assert_eq!(
            Scheduler::new(&c, 4).unwrap().timesteps(),
            [999.0, 749.0, 499.0, 249.0]
        );
        c.timestep_spacing = "leading".to_owned();
        c.steps_offset = 1;
        assert_eq!(
            Scheduler::new(&c, 4).unwrap().timesteps(),
            [751.0, 501.0, 251.0, 1.0]
        );
        c.timestep_spacing = "linspace".to_owned();
        assert_eq!(
            Scheduler::new(&c, 4).unwrap().timesteps(),
            [999.0, 666.0, 333.0, 0.0]
        );
        // Leading spacing scales the initial noise by √(σ² + 1).
        c.timestep_spacing = "leading".to_owned();
        let s = Scheduler::new(&c, 4).unwrap();
        let Kind::Euler { sigmas } = &s.kind else {
            panic!()
        };
        assert!((s.init_noise_sigma() - (sigmas[0] * sigmas[0] + 1.0).sqrt()).abs() < 1e-5);
        assert!(Scheduler::new(&c, 0).is_err());
        c.timestep_spacing = "karras".to_owned();
        assert!(Scheduler::new(&c, 2).is_err());
    }

    #[test]
    fn deis_timesteps_and_first_order_step() {
        let mut c =
            config(r#"{"_class_name": "DEISMultistepScheduler", "timestep_spacing": "linspace"}"#);
        assert_eq!(
            Scheduler::new(&c, 4).unwrap().timesteps(),
            [999.0, 749.0, 500.0, 250.0]
        );
        c.timestep_spacing = "leading".to_owned();
        c.steps_offset = 1;
        assert_eq!(
            Scheduler::new(&c, 4).unwrap().timesteps(),
            [801.0, 601.0, 401.0, 201.0]
        );
        c.timestep_spacing = "trailing".to_owned();
        let mut s = Scheduler::new(&c, 1).unwrap();
        assert_eq!(s.timesteps(), [999.0]);
        assert_eq!((s.init_noise_sigma(), s.input_scale(0)), (1.0, 1.0));
        // One step ends at σ of training timestep 0: x0 = x - σ_s ε (in
        // the Karras parametrisation), re-noised to that σ.
        let Kind::Deis { sigmas, .. } = &s.kind else {
            panic!()
        };
        let (from, to) = (sigmas[0], sigmas[1]);
        let a0 = c.alphas_cumprod().unwrap()[0];
        assert_eq!(to, ((1.0 - a0) / a0).sqrt());
        let mut x = vec![0.5];
        s.step(0, &[0.25], &mut x, None).unwrap();
        let (alpha_s, alpha_t) = (
            1.0 / (from * from + 1.0).sqrt(),
            1.0 / (to * to + 1.0).sqrt(),
        );
        let expected = alpha_t * ((0.5 / alpha_s - from * 0.25) + to * 0.25);
        assert!((x[0] - expected).abs() < 1e-5, "{} {expected}", x[0]);
        c.solver_order = 4;
        assert!(Scheduler::new(&c, 2).is_err());
    }

    #[test]
    fn deis_steps_on_the_same_timestep_are_refused() {
        for spacing in ["linspace", "leading"] {
            let mut c = config(r#"{"_class_name": "DEISMultistepScheduler"}"#);
            c.timestep_spacing = spacing.to_owned();
            for steps in [1, 15, 499, 1000] {
                let Ok(mut schedule) = Scheduler::new(&c, steps) else {
                    assert_eq!(steps, 1000, "{spacing}");
                    continue;
                };
                let mut x = [0.5, -0.25];
                for step in 0..steps {
                    schedule.step(step, &[0.1, 0.2], &mut x, None).unwrap();
                }
                assert!(x.iter().all(|v| v.is_finite()), "{spacing} {steps}: {x:?}");
            }
        }
    }

    #[test]
    fn absurd_schedules_are_refused() {
        for (field, value) in [
            ("num_train_timesteps", serde_json::json!(1u64 << 31)),
            ("num_train_timesteps", serde_json::json!(1)),
            ("steps_offset", serde_json::json!(u32::MAX)),
            ("beta_start", serde_json::json!(-1.0)),
            ("beta_start", serde_json::json!(0.0)),
            ("beta_end", serde_json::json!(2.0)),
        ] {
            let json = serde_json::json!({ field: value }).to_string();
            assert!(
                matches!(
                    Scheduler::new(&config(&json), 1),
                    Err(Error::Unsupported(_))
                ),
                "{json}"
            );
        }
        assert!(Scheduler::new(&config("{}"), 1).is_ok());
    }

    #[test]
    fn lcm_timesteps_and_last_step() {
        let c = config(
            r#"{"_class_name": "LCMScheduler", "original_inference_steps": 50,
                "set_alpha_to_one": true, "timestep_scaling": 10.0}"#,
        );
        let mut s = Scheduler::new(&c, 4).unwrap();
        assert_eq!(s.timesteps(), [999.0, 759.0, 499.0, 259.0]);
        assert_eq!(s.init_noise_sigma(), 1.0);
        assert!(s.needs_noise(0) && !s.needs_noise(3));
        assert!(s.step(0, &[0.0], &mut [1.0], None).is_err());
        // Last step: the denoised sample, c_out x0 + c_skip x.
        let mut x = vec![1.0];
        s.step(3, &[0.0], &mut x, None).unwrap();
        let alpha = c.alphas_cumprod().unwrap()[259];
        let scaled = 2590.0f32;
        let c_skip = 0.25 / (scaled * scaled + 0.25);
        let c_out = scaled / (scaled * scaled + 0.25).sqrt();
        assert!((x[0] - (c_out / alpha.sqrt() + c_skip)).abs() < 1e-5);
    }

    #[test]
    fn noise_is_standard_normal_and_reproducible() {
        let a = gaussian_noise(42, 20001);
        assert_eq!(a.len(), 20001);
        assert_eq!(a, gaussian_noise(42, 20001));
        assert_ne!(a[..10], gaussian_noise(43, 10)[..]);
        // A prefix of a longer draw is the shorter draw.
        assert_eq!(a[..7], gaussian_noise(42, 7)[..]);
        let mean = a.iter().map(|&v| f64::from(v)).sum::<f64>() / a.len() as f64;
        let var = a
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / a.len() as f64;
        assert!(
            mean.abs() < 0.03 && (var - 1.0).abs() < 0.05,
            "{mean} {var}"
        );
        // Pinned values: the fixture script draws the same.
        let first = gaussian_noise(0, 2);
        let mut state = 0u64;
        let (x, y) = (splitmix64(&mut state), splitmix64(&mut state));
        assert_eq!(x, 0xe220_a839_7b1d_cdaf);
        let u = ((x >> 11) + 1) as f64 / (1u64 << 53) as f64;
        let v = (y >> 11) as f64 / (1u64 << 53) as f64;
        let r = (-2.0 * u.ln()).sqrt();
        assert!((f64::from(first[0]) - r * (2.0 * std::f64::consts::PI * v).cos()).abs() < 1e-6);
    }

    #[test]
    fn timestep_embedding_layout() {
        let e = timestep_embedding(0.0, 6, true, 0.0);
        assert_eq!(e, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        let e = timestep_embedding(1.0, 4, false, 1.0);
        // Frequencies exp(-ln(1e4) i / (2 - 1)) = [1, 1e-4].
        assert!((e[0] - 1f32.sin()).abs() < 1e-6 && (e[1] - 1e-4).abs() < 1e-7);
        assert!((e[2] - 1f32.cos()).abs() < 1e-6);
        assert_eq!(timestep_embedding(3.0, 5, true, 0.0).len(), 5);
        let g = guidance_embedding(1.0, 4);
        assert_eq!(g, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn rgba_conversion_rounds_and_clamps() {
        assert_eq!(
            to_rgba(&[-1.0, 0.0, 1.0, -3.0, 3.0, 1.0 / 255.0 - 1.0]),
            [0, 128, 255, 255, 0, 255, 0, 255]
        );
    }

    #[test]
    fn pipeline_files() {
        let index = PipelineIndex::parse(
            br#"{"_class_name": "StableDiffusionPipeline", "_diffusers_version": "0.21",
                "unet": ["diffusers", "UNet2DConditionModel"], "safety_checker": [null, null],
                "vae": ["diffusers", "AutoencoderTiny"]}"#,
        )
        .unwrap();
        assert_eq!(index.class_name, "StableDiffusionPipeline");
        assert_eq!(index.class_of("vae"), Some("AutoencoderTiny"));
        assert_eq!(index.class_of("safety_checker"), None);

        let listing = |files: &[&str]| files.iter().map(|f| (*f).to_owned()).collect::<Vec<_>>();
        let available = listing(&[
            "model_index.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "text_encoder/pytorch_model.bin",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "scheduler/scheduler_config.json",
            "README.md",
        ]);
        let (metadata, weights) = needed_files(&available).unwrap().unwrap();
        assert!(metadata.contains(&"tokenizer/merges.txt".to_owned()));
        assert!(!metadata.contains(&"tokenizer/special_tokens_map.json".to_owned()));
        assert_eq!(
            weights,
            [
                "text_encoder/model.safetensors",
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/diffusion_pytorch_model.safetensors"
            ]
        );
        let missing = listing(&["model_index.json", "unet/config.json"]);
        assert!(needed_files(&missing).unwrap().is_err());
        let taesd = listing(&["config.json", "diffusion_pytorch_model.safetensors"]);
        assert_eq!(
            needed_files(&taesd).unwrap().unwrap(),
            (
                vec!["config.json".to_owned()],
                vec!["diffusion_pytorch_model.safetensors".to_owned()]
            )
        );
        let llm = listing(&["config.json", "tokenizer.json", "model.safetensors"]);
        assert!(needed_files(&llm).is_none());
    }

    #[test]
    fn picks_transformer_and_sharded_weights() {
        let listing = |files: &[&str]| files.iter().map(|f| (*f).to_owned()).collect::<Vec<_>>();
        let available = listing(&[
            "model_index.json",
            "scheduler/scheduler_config.json",
            "tokenizer/tokenizer.json",
            "text_encoder/config.json",
            "text_encoder/model.safetensors.index.json",
            "text_encoder/model-00002-of-00002.safetensors",
            "text_encoder/model-00001-of-00002.safetensors",
            "text_encoder/model-extra.safetensors",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ]);
        let (metadata, weights) = needed_files(&available).unwrap().unwrap();
        assert!(metadata.contains(&"tokenizer/tokenizer.json".to_owned()));
        assert!(metadata.contains(&"text_encoder/model.safetensors.index.json".to_owned()));
        assert!(metadata.contains(&"transformer/config.json".to_owned()));
        assert_eq!(
            weights,
            [
                "text_encoder/model-00001-of-00002.safetensors",
                "text_encoder/model-00002-of-00002.safetensors",
                "transformer/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors"
            ]
        );
        // Shards without their index are not a checkpoint.
        let no_index: Vec<String> = available
            .iter()
            .filter(|f| !f.ends_with(".index.json"))
            .cloned()
            .collect();
        assert!(needed_files(&no_index).unwrap().is_err());
        assert!(is_component_shard(
            "text_encoder",
            "text_encoder/model-00001-of-00002.safetensors"
        ));
        assert!(!is_component_shard(
            "text_encoder",
            "text_encoder/model-a-of-2.safetensors"
        ));
        assert!(!is_component_shard(
            "vae",
            "text_encoder/model-00001-of-00002.safetensors"
        ));
    }

    #[test]
    fn scm_schedules_match_diffusers() {
        assert_eq!(scm_timesteps(2), [SCM_MAX_TIMESTEP, 1.3, 0.0]);
        assert_eq!(scm_timesteps(1), [SCM_MAX_TIMESTEP, 0.0]);
        let four = scm_timesteps(4);
        assert_eq!(four.len(), 5);
        assert!((four[1] - 1.1781).abs() < 1e-6 && four[4] == 0.0);
        // Pure noise: a network time of about 1; the end: 0.
        assert!((scm_network_time(SCM_MAX_TIMESTEP) - 1.0).abs() < 1e-4);
        assert_eq!(scm_network_time(0.0), 0.0);
    }

    #[test]
    fn clip_tokenizer_encodes_words_with_end_of_word_markers() {
        let vocab = br#"{"a": 0, "b": 1, "a</w>": 2, "b</w>": 3, "ab</w>": 4, "!</w>": 5,
            "<|startoftext|>": 6, "<|endoftext|>": 7}"#;
        let merges = b"#version: 0.2
a b</w>
";
        let t = clip_tokenizer(vocab, merges).unwrap();
        // "AB  a!" -> "ab a!" -> [ab, a, !]
        assert_eq!(t.encode("AB  a!", true).unwrap(), [6, 4, 2, 5, 7]);
        let ids = clip_input_ids(&t, "ab", 5, 7).unwrap();
        assert_eq!(ids, [6, 4, 7, 7, 7]);
        let ids = clip_input_ids(&t, "a a a a a", 4, 0).unwrap();
        assert_eq!(ids, [6, 2, 2, 7]);
        assert_eq!(
            clip_pad_token(&json!({"pad_token": {"content": "!"}})).as_deref(),
            Some("!")
        );
    }
}
