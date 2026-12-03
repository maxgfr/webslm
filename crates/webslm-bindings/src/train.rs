//! On-device training, shared by both bindings (`WasmTrainer` in
//! `webslm-wasm`, `NativeTrainer` in `webslm-node`): options, data groups
//! and examples, step reports, and the trainer on either backend.
//!
//! A trainer loads its own f32 copy of the model (the inference model may
//! hold quantized weights), takes its data group by group and example by
//! example (token ids and teacher values as typed arrays, the rest as
//! JSON), runs one optimizer step per call and exports what it trained as
//! a PEFT adapter.

use serde::{Deserialize, Serialize};
use webslm_core::{Checkpoint, ModelConfig, WeightSource};
use webslm_cpu::CpuBackend;
use webslm_gpu::GpuBackend;
use webslm_models::train::{
    Example, ExampleTeacher, Group, OptimizerOptions, Reduction, Sampling, Schedule, StepReport,
    TrainMethod, TrainOptions, TrainParams, Trainer,
};

use crate::error::{BindingError, INVALID_STATE};
use crate::options::{Device, parse_device, parse_json};

/// Options of `Trainer.load`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TrainOptionsJs {
    /// `"lora"` (default) or `"full"` (dense deltas of whole matrices).
    pub method: Option<String>,
    /// LoRA rank (default 8).
    pub rank: Option<usize>,
    /// LoRA alpha (default: twice the rank).
    pub alpha: Option<f32>,
    /// Projections to train (default `["all"]`): `q_proj`, `k_proj`,
    /// `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, or the
    /// groups `attention`, `mlp`, `all`.
    pub targets: Option<Vec<String>>,
    /// Layer indices to train (default: all).
    pub layers: Option<Vec<usize>>,
    /// Optimizer steps the schedule spans (required).
    pub steps: usize,
    /// Peak learning rate (default 5e-4).
    pub lr: Option<f32>,
    pub beta1: Option<f32>,
    pub beta2: Option<f32>,
    pub eps: Option<f32>,
    /// Decoupled weight decay (default 0).
    pub weight_decay: Option<f32>,
    /// Linear warmup steps (default 0).
    pub warmup_steps: Option<usize>,
    /// `"cosine"` (default), `"linear"` or `"constant"`.
    pub schedule: Option<String>,
    /// Rows (tokens) per micro-batch (default: about 4096).
    pub micro_batch: Option<usize>,
    /// Recompute the activations of trained layers in the backward pass
    /// instead of storing them (default true).
    pub checkpointing: Option<bool>,
    /// Bound on `‖W + Δ‖ / ‖W‖ - 1` of each trained matrix, applied after
    /// every step.
    pub max_norm_ratio: Option<f32>,
    /// Seed of the LoRA initialization and of the sampling (default 0).
    pub seed: Option<u64>,
    /// `"auto"` (default: the GPU when there is one), `"webgpu"` (or
    /// `"gpu"`) or `"cpu"`.
    pub device: Option<String>,
}

impl TrainOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        if json.trim().is_empty() {
            return Err(BindingError::invalid_argument("training needs `steps`"));
        }
        parse_json(json, "training options")
    }

    /// The requested device, `auto` when unset: training is compute-bound,
    /// so `auto` takes the GPU whenever there is one.
    pub fn device(&self) -> Result<Device, BindingError> {
        match self.device {
            None => Ok(Device::Auto),
            Some(_) => parse_device(self.device.as_deref()),
        }
    }

    pub fn to_options(&self) -> Result<TrainOptions, BindingError> {
        let rank = self.rank.unwrap_or(8);
        let method = match self.method.as_deref() {
            None | Some("lora") => TrainMethod::Lora {
                rank,
                alpha: self.alpha.unwrap_or(2.0 * rank as f32),
            },
            Some("full") => TrainMethod::Full,
            Some(other) => {
                return Err(BindingError::invalid_argument(format!(
                    "training method `{other}` (expected lora or full)"
                )));
            }
        };
        let schedule = match self.schedule.as_deref() {
            None | Some("cosine") => Schedule::Cosine,
            Some("linear") => Schedule::Linear,
            Some("constant") => Schedule::Constant,
            Some(other) => {
                return Err(BindingError::invalid_argument(format!(
                    "schedule `{other}` (expected cosine, linear or constant)"
                )));
            }
        };
        let defaults = OptimizerOptions::default();
        let mut options = TrainOptions::new(
            TrainParams {
                method,
                targets: self
                    .targets
                    .clone()
                    .unwrap_or_else(|| vec!["all".to_owned()]),
                layers: self.layers.clone(),
            },
            self.steps,
        );
        options.optimizer = OptimizerOptions {
            lr: self.lr.unwrap_or(defaults.lr),
            beta1: self.beta1.unwrap_or(defaults.beta1),
            beta2: self.beta2.unwrap_or(defaults.beta2),
            eps: self.eps.unwrap_or(defaults.eps),
            weight_decay: self.weight_decay.unwrap_or(defaults.weight_decay),
            warmup_steps: self.warmup_steps.unwrap_or(defaults.warmup_steps),
            schedule,
        };
        options.micro_batch = self.micro_batch;
        options.checkpointing = self.checkpointing.unwrap_or(true);
        options.max_norm_ratio = self.max_norm_ratio;
        options.seed = self.seed.unwrap_or(0);
        Ok(options)
    }
}

/// A data group of `Trainer.addGroup` (its examples come one by one).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TrainGroupJs {
    /// Sequences drawn per step (default 8).
    pub batch_size: Option<usize>,
    /// Weight of the group's loss in the step's total (default 1).
    pub weight: Option<f32>,
    /// Weight of the cross-entropy term (default 1).
    pub ce: Option<f32>,
    /// Weight of the KL(teacher ‖ model) term (default 0).
    pub kl: Option<f32>,
    /// `"token"` (default: mean over tokens) or `"sequence"` (sum over each
    /// sequence's tokens, mean over sequences).
    pub reduction: Option<String>,
    /// `"random"` (default: with replacement, seeded), `"sequential"`.
    pub sampling: Option<String>,
    /// Sampling weights, one per example (random sampling).
    pub sample_weights: Option<Vec<f32>>,
}

impl TrainGroupJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "training group")
    }

    /// The group, without examples yet.
    pub fn to_group(&self) -> Result<Group, BindingError> {
        let mut group = Group::new(Vec::new(), self.batch_size.unwrap_or(8));
        group.weight = self.weight.unwrap_or(1.0);
        group.ce = self.ce.unwrap_or(1.0);
        group.kl = self.kl.unwrap_or(0.0);
        group.reduction = match self.reduction.as_deref() {
            None | Some("token") => Reduction::Token,
            Some("sequence") => Reduction::Sequence,
            Some(other) => {
                return Err(BindingError::invalid_argument(format!(
                    "reduction `{other}` (expected token or sequence)"
                )));
            }
        };
        group.sampling = match (self.sampling.as_deref(), &self.sample_weights) {
            (None | Some("random"), None) => Sampling::Random,
            (None | Some("random"), Some(w)) => Sampling::Weighted(w.clone()),
            (Some("sequential"), None) => Sampling::Sequential,
            (Some("sequential"), Some(_)) => {
                return Err(BindingError::invalid_argument(
                    "sampleWeights need random sampling",
                ));
            }
            (Some(other), _) => {
                return Err(BindingError::invalid_argument(format!(
                    "sampling `{other}` (expected random or sequential)"
                )));
            }
        };
        Ok(group)
    }
}

/// One example of `Trainer.addExample`: `teacher` is `"none"`, `"base"`
/// (the model without the trained delta), `"topk"` (`k` ids and
/// probabilities per prediction in `teacher_ids` / `teacher_values`) or
/// `"logits"` (`vocab` logits per prediction in `teacher_values`).
pub fn example(
    ids: Vec<u32>,
    weights: Option<Vec<f32>>,
    teacher: &str,
    k: usize,
    teacher_ids: Option<Vec<u32>>,
    teacher_values: Option<Vec<f32>>,
) -> Result<Example, BindingError> {
    let missing =
        |what: &str| BindingError::invalid_argument(format!("a {teacher} teacher needs {what}"));
    let teacher = match teacher {
        "" | "none" => ExampleTeacher::None,
        "base" => ExampleTeacher::Base,
        "topk" => ExampleTeacher::TopK {
            k,
            ids: teacher_ids.ok_or_else(|| missing("ids"))?,
            probs: teacher_values.ok_or_else(|| missing("probabilities"))?,
        },
        "logits" => ExampleTeacher::Logits(teacher_values.ok_or_else(|| missing("logits"))?),
        other => {
            return Err(BindingError::invalid_argument(format!(
                "teacher `{other}` (expected none, base, topk or logits)"
            )));
        }
    };
    Ok(Example {
        ids,
        weights,
        teacher,
    })
}

/// What a step reports: `{ step, lr, loss, groupLosses, tokens, clamped,
/// timeMs }`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StepReportJs {
    /// Index of the step (from 0).
    pub step: usize,
    /// Learning rate the step used.
    pub lr: f32,
    /// Weighted total loss.
    pub loss: f32,
    /// Loss of each group.
    pub group_losses: Vec<f32>,
    /// Predictions in the step.
    pub tokens: usize,
    /// Trained matrices whose norm bound scaled them back.
    pub clamped: usize,
    /// Wall time of the step.
    pub time_ms: f64,
}

impl StepReportJs {
    pub fn new(report: &StepReport, time_ms: f64) -> Self {
        Self {
            step: report.step,
            lr: report.lr,
            loss: report.loss,
            group_losses: report.group_losses.clone(),
            tokens: report.tokens,
            clamped: report.clamped,
            time_ms,
        }
    }
}

/// What `Trainer.info()` reports.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainerInfo {
    /// `"webgpu"` (`"gpu"` natively) or `"cpu"`.
    pub device: &'static str,
    /// The GPU adapter's name, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// Why `auto` fell back to the CPU, when it did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_note: Option<String>,
    /// `"lora"` or `"full"`.
    pub method: &'static str,
    /// Trainable values.
    pub trainable_parameters: usize,
    /// Trained modules, e.g. `"model.layers.4.mlp.gate_proj"`.
    pub modules: Vec<String>,
    /// Steps the schedule spans.
    pub steps: usize,
    /// Steps done.
    pub steps_done: usize,
    pub vocab_size: usize,
}

/// A trainer on one of the backends, and the groups it is being given.
pub enum TrainEngine {
    Cpu(Box<Trainer<CpuBackend>>),
    Gpu(Box<Trainer<GpuBackend>>),
}

macro_rules! with_trainer {
    ($engine:expr, $t:ident => $body:expr) => {
        match $engine {
            TrainEngine::Cpu($t) => $body,
            TrainEngine::Gpu($t) => $body,
        }
    };
}

impl TrainEngine {
    /// Loads the model of `source` on `gpu`, or on the CPU when `None`.
    pub async fn load<S: WeightSource>(
        source: &S,
        options: TrainOptions,
        gpu: Option<GpuBackend>,
    ) -> Result<Self, BindingError> {
        let config = ModelConfig::from_slice(&source.read("config.json", None).await?)?;
        let checkpoint = Checkpoint::open(source).await?;
        Ok(match gpu {
            Some(gpu) => Self::Gpu(Box::new(
                Trainer::load(&config, &checkpoint, gpu, options).await?,
            )),
            None => Self::Cpu(Box::new(
                Trainer::load(&config, &checkpoint, CpuBackend, options).await?,
            )),
        })
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    /// Describes the trainer; `device` is the GPU's name in [`Self::Gpu`].
    pub fn info(&self, gpu_name: &'static str) -> TrainerInfo {
        with_trainer!(self, t => TrainerInfo {
            device: if self.is_gpu() { gpu_name } else { "cpu" },
            adapter: None,
            device_note: None,
            method: match t.options().params.method {
                TrainMethod::Lora { .. } => "lora",
                TrainMethod::Full => "full",
            },
            trainable_parameters: t.trainable_parameters(),
            modules: t.trained_modules(),
            steps: t.options().steps,
            steps_done: t.steps_done(),
            vocab_size: t.vocab_size(),
        })
    }

    pub fn set_groups(&mut self, groups: Vec<Group>) -> Result<(), BindingError> {
        with_trainer!(self, t => t.set_groups(groups))?;
        Ok(())
    }

    /// One optimizer step.
    pub async fn step(&mut self) -> Result<StepReport, BindingError> {
        Ok(with_trainer!(self, t => t.step().await)?)
    }

    /// The trained delta as files: `"peft"` (`adapter_config.json` and
    /// `adapter_model.safetensors`, LoRA factors or exact full-rank
    /// factors of dense deltas) or `"dense"` (`delta.safetensors`, one
    /// `<module>.weight` delta per matrix).
    pub async fn files(
        &self,
        format: &str,
        base_model: Option<&str>,
    ) -> Result<Vec<(String, Vec<u8>)>, BindingError> {
        let delta = with_trainer!(self, t => t.delta().await)?;
        match format {
            "" | "peft" => Ok(delta.peft_files(base_model)?),
            "dense" => Ok(vec![(
                "delta.safetensors".to_owned(),
                delta.to_dense_safetensors(),
            )]),
            other => Err(BindingError::invalid_argument(format!(
                "export format `{other}` (expected peft or dense)"
            ))),
        }
    }
}

/// Groups being given to a trainer, set on it by [`TrainData::commit`].
#[derive(Default)]
pub struct TrainData {
    groups: Vec<Group>,
}

impl TrainData {
    /// Adds a group; returns its index.
    pub fn add_group(&mut self, json: &str) -> Result<usize, BindingError> {
        self.groups.push(TrainGroupJs::parse(json)?.to_group()?);
        Ok(self.groups.len() - 1)
    }

    pub fn add_example(&mut self, group: usize, example: Example) -> Result<(), BindingError> {
        let Some(g) = self.groups.get_mut(group) else {
            return Err(BindingError::new(
                INVALID_STATE,
                format!("no training group {group}"),
            ));
        };
        g.examples.push(example);
        Ok(())
    }

    /// The groups added so far, leaving none.
    pub fn take_groups(&mut self) -> Vec<Group> {
        std::mem::take(&mut self.groups)
    }

    /// Sets the groups on `engine` (they replace earlier ones).
    pub fn commit(&mut self, engine: &mut TrainEngine) -> Result<(), BindingError> {
        engine.set_groups(std::mem::take(&mut self.groups))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_training_options() {
        let parsed = TrainOptionsJs::parse(
            r#"{"method":"full","targets":["mlp"],"layers":[4,5],"steps":10,"lr":1e-3,
               "warmupSteps":2,"schedule":"linear","maxNormRatio":0.1,"device":"gpu"}"#,
        )
        .unwrap();
        let options = parsed.to_options().unwrap();
        assert_eq!(options.params.method, TrainMethod::Full);
        assert_eq!(options.params.targets, vec!["mlp".to_owned()]);
        assert_eq!(options.params.layers, Some(vec![4, 5]));
        assert_eq!(options.steps, 10);
        assert_eq!(options.optimizer.lr, 1e-3);
        assert_eq!(options.optimizer.warmup_steps, 2);
        assert_eq!(options.optimizer.schedule, Schedule::Linear);
        assert_eq!(options.max_norm_ratio, Some(0.1));
        assert_eq!(parsed.device().unwrap(), Device::WebGpu);

        let lora = TrainOptionsJs::parse(r#"{"steps":1,"rank":4}"#).unwrap();
        assert_eq!(
            lora.to_options().unwrap().params.method,
            TrainMethod::Lora {
                rank: 4,
                alpha: 8.0
            }
        );
        assert_eq!(lora.device().unwrap(), Device::Auto);
        assert!(TrainOptionsJs::parse("").is_err());
        assert!(TrainOptionsJs::parse(r#"{"steps":1,"bogus":1}"#).is_err());
        let bad = TrainOptionsJs::parse(r#"{"steps":1,"method":"qlora"}"#).unwrap();
        assert!(bad.to_options().is_err());
    }

    #[test]
    fn parses_groups_and_examples() {
        let group = TrainGroupJs::parse(
            r#"{"batchSize":4,"ce":0.5,"kl":2,"reduction":"sequence","sampleWeights":[1,3]}"#,
        )
        .unwrap()
        .to_group()
        .unwrap();
        assert_eq!(group.batch_size, 4);
        assert_eq!(group.kl, 2.0);
        assert_eq!(group.reduction, Reduction::Sequence);
        assert_eq!(group.sampling, Sampling::Weighted(vec![1.0, 3.0]));
        assert!(
            TrainGroupJs::parse(r#"{"sampling":"sequential","sampleWeights":[1]}"#)
                .unwrap()
                .to_group()
                .is_err()
        );

        let e = example(
            vec![1, 2, 3],
            None,
            "topk",
            1,
            Some(vec![4, 5]),
            Some(vec![0.5, 0.25]),
        )
        .unwrap();
        assert_eq!(
            e.teacher,
            ExampleTeacher::TopK {
                k: 1,
                ids: vec![4, 5],
                probs: vec![0.5, 0.25]
            }
        );
        assert!(example(vec![1, 2], None, "topk", 1, None, None).is_err());
        assert!(example(vec![1, 2], None, "oracle", 0, None, None).is_err());
        assert_eq!(
            example(vec![1, 2], None, "base", 0, None, None)
                .unwrap()
                .teacher,
            ExampleTeacher::Base
        );

        let mut data = TrainData::default();
        assert_eq!(data.add_group("{}").unwrap(), 0);
        assert!(data.add_example(0, e).is_ok());
        assert!(
            data.add_example(1, example(vec![1, 2], None, "none", 0, None, None).unwrap())
                .is_err()
        );
    }
}
