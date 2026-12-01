//! LoRA adapters on a loaded model: apply, swap and remove.
//!
//! An adapter enters the computation in one of two ways ([`AdapterMode`]):
//!
//! - **unmerged** (the default): the weights stay as loaded and every
//!   adapted linear layer adds the adapter's delta in f32,
//!   `y = x·Wᵀ + (x·Aᵀ)·(s·B)ᵀ` (PEFT's LoRA layer, with
//!   `s = scaling · scale` folded into `B`), through the backend's ordinary
//!   f32 matmuls. `A` and `B` are small f32 matrices per layer: for
//!   projections stored stacked, `A` stacks the adapted parts' `lora_A` and
//!   `B` places each part's `lora_B` in that part's rows and its module's
//!   columns, zeros elsewhere. The base weights are never touched, so the
//!   delta is the same f32 computation whatever their format: with f32
//!   activations, a `Q8_0` model whose matrices hold exact `Q8_0` values
//!   gives the logits of the f32 model with the same adapter bit for bit
//!   on the CPU (same kernels on the same values). Applying, swapping and
//!   removing replace these factors without reading the base checkpoint,
//!   and removing gives the base logits bit for bit. Decoding pays two
//!   small matmuls per adapted layer.
//! - **merged**: the adapter is merged into the weight matrices it targets,
//!   `W' = W + s · B·A`, in f32 and before the matrix is converted to the
//!   model's weight format, so decoding runs at the speed of the base
//!   model. On a quantized (or half-precision) model `W'` is rounded to that
//!   format again, so the result is neither the quantized base plus the
//!   adapter nor the f32 reference.
//!
//! Merging needs the base weights in full precision, so in merged mode
//! [`TextModel::apply_adapter`] and [`TextModel::remove_adapter`] read the
//! affected matrices again from the base checkpoint (one tensor at a time,
//! by byte range) instead of keeping copies:
//!
//! - **apply** reads every module the adapter targets, merges and converts
//!   it, plus the modules a previous adapter changed and the new one does
//!   not (restored as loaded): applying another adapter swaps them;
//! - **remove** reads the modules of the current adapter again and converts
//!   them exactly as the first load did, so the logits are bit-identical to
//!   those of the base model, quantized formats included.
//!
//! Projections the model stores stacked (query, key and value; gate and
//! up) are rebuilt whole: every part is read, the adapted ones merged in
//! f32 under their own names, then the parts are converted and stacked as
//! at load. The new weights are uploaded to the model's backend (CPU or
//! GPU) and replace the old ones.
//!
//! The new weights replace the old ones only once all of them are ready: a
//! failed apply (unreadable source, adapter that does not fit) leaves the
//! model unchanged. Every state filled before a change is stale afterwards
//! (see [`State::is_stale`](crate::State::is_stale)).

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::lora::{LinearInfo, LoraModule};
use webslm_core::{HostWeight, LoraAdapter, LoraMerge, TensorTransform, WeightData, WeightSource};
use webslm_ops::Backend;

use crate::blocks::{LinearPart, LoraFactors};
use crate::error::{ModelError, Result, backend};
use crate::session::LanguageModel;
use crate::text::TextModel;

/// How a LoRA adapter enters the computation ([`crate::LoadOptions::adapter_mode`];
/// see [the module documentation](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AdapterMode {
    /// Kept beside the weights, its delta added in f32 (the default): the
    /// quantized weights and the adapter each keep their precision, every
    /// weight format computes `W·x + s·B(A·x)` with the same f32 delta
    /// (`Q8_0`-exact weights with f32 activations give the f32 logits bit
    /// for bit, adapter included), and apply, swap and remove read nothing
    /// again. Costs two small f32 matmuls per adapted layer.
    #[default]
    Unmerged,
    /// Merged into the weights before they are converted to their format:
    /// no cost at decode time, but `W + s·B·A` is rounded to the weight
    /// format again, which loses part of the adapter on quantized formats.
    Merged,
}

impl AdapterMode {
    /// `"unmerged"` or `"merged"`, as [`str::parse`] reads it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unmerged => "unmerged",
            Self::Merged => "merged",
        }
    }
}

impl fmt::Display for AdapterMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AdapterMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "unmerged" => Ok(Self::Unmerged),
            "merged" => Ok(Self::Merged),
            other => Err(format!(
                "adapter mode `{other}` (expected unmerged or merged)"
            )),
        }
    }
}

/// A LoRA adapter to apply at load ([`crate::LoadOptions::adapter`]).
#[derive(Debug, Clone)]
pub struct AdapterOptions {
    /// The adapter, from [`LoraAdapter::load`].
    pub adapter: Arc<LoraAdapter>,
    /// Multiplies the adapter's delta: `1.0` applies it as trained, `0.0`
    /// leaves the base unchanged.
    pub scale: f32,
}

impl AdapterOptions {
    /// The adapter at scale 1.
    pub fn new(adapter: impl Into<Arc<LoraAdapter>>) -> Self {
        Self {
            adapter: adapter.into(),
            scale: 1.0,
        }
    }

    /// Sets the scale.
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    pub(crate) fn merge(&self) -> LoraMerge<'_> {
        LoraMerge::new(&self.adapter, self.scale)
    }
}

/// What an adapter changed in a model.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterReport {
    /// Adapted modules, sorted (e.g. `model.layers.0.self_attn.q_proj`).
    pub modules: Vec<String>,
    /// The scale the adapter was applied with.
    pub scale: f32,
    /// Largest rank over the adapted modules.
    pub rank: usize,
    /// `base_model_name_or_path` from `adapter_config.json`, when set.
    pub base_model: Option<String>,
    /// How the adapter runs.
    pub mode: AdapterMode,
}

impl AdapterReport {
    fn new(adapter: &LoraAdapter, modules: Vec<String>, scale: f32, mode: AdapterMode) -> Self {
        Self {
            modules,
            scale,
            rank: adapter.max_rank(),
            base_model: adapter.config().base_model.clone(),
            mode,
        }
    }
}

/// The factors of `adapter` on a linear layer made of `parts` (its rows,
/// in order), for an unmerged adapter ([`LoraFactors`]): `A` (`[R, in]`)
/// stacks the `lora_A` of every adapted module in part order (a module
/// split over several parts, like Qwen3.5's gated query, appears once), and
/// row `r` of `B` (`[out, R]`) holds `scale · scaling · lora_B` of the
/// checkpoint row it comes from in its module's columns, zeros elsewhere.
/// `None` when the adapter leaves the layer alone.
fn unmerged_factors(
    parts: &[LinearPart],
    in_features: usize,
    out_features: usize,
    adapter: &LoraAdapter,
    scale: f32,
) -> Result<Option<(HostWeight, HostWeight)>> {
    // Each adapted module with the first column of its rank block.
    let mut modules: Vec<(&str, &LoraModule, usize)> = Vec::new();
    let mut rank = 0;
    for part in parts {
        let Some(module) = adapter.module(&part.name) else {
            continue;
        };
        if modules.iter().any(|(name, ..)| *name == part.name) {
            continue;
        }
        if module.in_features != in_features || module.out_features != part.out_features {
            return Err(webslm_core::Error::Adapter(format!(
                "`{}` is {}x{in_features} in the model, the adapter expects {}x{}",
                part.name, part.out_features, module.out_features, module.in_features
            ))
            .into());
        }
        modules.push((&part.name, module, rank));
        rank += module.rank;
    }
    if modules.is_empty() {
        return Ok(None);
    }
    let a: Vec<f32> = modules
        .iter()
        .flat_map(|(_, m, _)| m.a.iter().copied())
        .collect();
    let mut b = vec![0f32; out_features * rank];
    let mut row = 0;
    for part in parts {
        let len = part.len();
        if let Some(&(_, module, column)) = modules.iter().find(|(name, ..)| *name == part.name) {
            // The factor `LoraModule::merge_into` applies.
            let factor = (module.scaling * f64::from(scale)) as f32;
            let r = module.rank;
            for i in 0..len {
                let source = part.rows.as_ref().map_or(i, |rows| rows[i]);
                let out = &mut b[(row + i) * rank + column..][..r];
                for (o, &v) in out.iter_mut().zip(&module.b[source * r..][..r]) {
                    *o = v * factor;
                }
            }
        }
        row += len;
    }
    if row != out_features {
        return Err(ModelError::Weights(format!(
            "the parts of `{}` hold {row} rows, the layer {out_features}",
            parts[0].name
        )));
    }
    let a = HostWeight {
        rows: rank,
        cols: in_features,
        data: WeightData::F32(a),
    };
    let b = HostWeight {
        rows: out_features,
        cols: rank,
        data: WeightData::F32(b),
    };
    Ok(Some((a, b)))
}

/// Runs two transforms, in order, on the tensors each claims.
pub(crate) struct ChainTransform<'a>(pub [&'a dyn TensorTransform; 2]);

impl TensorTransform for ChainTransform<'_> {
    fn applies_to(&self, name: &str) -> bool {
        self.0.iter().any(|t| t.applies_to(name))
    }

    fn apply(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        values: &mut [f32],
    ) -> webslm_core::Result<()> {
        for t in self.0 {
            if t.applies_to(name) {
                t.apply(name, rows, cols, values)?;
            }
        }
        Ok(())
    }
}

impl<B: Backend> TextModel<B> {
    /// Every checkpoint matrix of the linear layers (the parts of stacked
    /// projections separately), as adapters name them.
    fn linear_infos(&self) -> Vec<LinearInfo<'_>> {
        self.linears()
            .into_iter()
            .flat_map(|l| {
                l.parts().iter().map(|part| LinearInfo {
                    name: &part.name,
                    out_features: part.out_features,
                    in_features: l.in_features(),
                })
            })
            .collect()
    }

    /// Checks an adapter merged during [`TextModel::load`] against the
    /// loaded layers.
    pub(crate) fn check_merged_adapter(
        &self,
        options: &AdapterOptions,
        merge: &LoraMerge<'_>,
    ) -> Result<AdapterReport> {
        let modules = options.adapter.plan(&self.linear_infos())?;
        merge.finish()?;
        Ok(AdapterReport::new(
            &options.adapter,
            modules,
            options.scale,
            AdapterMode::Merged,
        ))
    }

    /// Applies `adapter` unmerged on the loaded layers, replacing the
    /// adapter applied before (if any), without invalidating states (the
    /// callers do).
    pub(crate) fn set_unmerged_adapter(
        &self,
        adapter: &LoraAdapter,
        scale: f32,
    ) -> Result<AdapterReport> {
        check_scale(scale)?;
        let modules = adapter.plan(&self.linear_infos())?;
        // Every factor is built and uploaded before any layer changes.
        let mut fresh = Vec::new();
        for linear in self.linears() {
            let factors = match unmerged_factors(
                linear.parts(),
                linear.in_features(),
                linear.out_features(),
                adapter,
                scale,
            )? {
                Some((a, b)) => Some(LoraFactors {
                    a: self.backend().upload_weight(a).map_err(backend)?,
                    b: self.backend().upload_weight(b).map_err(backend)?,
                }),
                None => None,
            };
            if factors.is_some() || linear.has_lora() {
                fresh.push((linear, factors));
            }
        }
        for (linear, factors) in fresh {
            drop(linear.replace_lora(factors)?);
        }
        let report = AdapterReport::new(adapter, modules, scale, AdapterMode::Unmerged);
        *self.adapter.borrow_mut() = Some(report.clone());
        Ok(report)
    }

    /// Drops the factors of an unmerged adapter, without invalidating
    /// states.
    fn clear_unmerged_adapter(&self) -> Result<()> {
        for linear in self.linears() {
            drop(linear.replace_lora(None)?);
        }
        *self.adapter.borrow_mut() = None;
        Ok(())
    }

    /// Applies `adapter`, its delta multiplied by `scale`, replacing the
    /// adapter applied before (if any), in the model's
    /// [`TextModel::adapter_mode`]:
    ///
    /// - unmerged, its factors are uploaded next to the weights, which do
    ///   not change (`checkpoint` is not read);
    /// - merged, `checkpoint` must be the base checkpoint the model was
    ///   loaded from: the targeted matrices are read from it again, merged
    ///   in f32 and converted to the format they were loaded in.
    ///
    /// Fails, leaving the model unchanged, when the adapter does not fit
    /// the model (see [`LoraAdapter::plan`]) or a read fails.
    pub async fn apply_adapter<S: WeightSource>(
        &self,
        checkpoint: &Checkpoint<S>,
        adapter: &LoraAdapter,
        scale: f32,
    ) -> Result<AdapterReport> {
        if self.adapter_mode() == AdapterMode::Unmerged {
            let report = self.set_unmerged_adapter(adapter, scale)?;
            self.weights_version.fetch_add(1, Ordering::AcqRel);
            return Ok(report);
        }
        check_scale(scale)?;
        let planned: BTreeSet<String> = adapter.plan(&self.linear_infos())?.into_iter().collect();
        let merge = LoraMerge::new(adapter, scale);
        let previous = self.adapter();
        let mut restore: BTreeSet<String> = previous
            .map(|p| p.modules.into_iter().collect())
            .unwrap_or_default();
        restore.retain(|m| !planned.contains(m));
        self.reload(checkpoint, &planned, &restore, Some(&merge))
            .await?;
        merge.finish()?;
        let report = AdapterReport::new(
            adapter,
            planned.into_iter().collect(),
            scale,
            AdapterMode::Merged,
        );
        *self.adapter.borrow_mut() = Some(report.clone());
        Ok(report)
    }

    /// Removes the current adapter: the model then gives exactly the logits
    /// of the base. Unmerged, its factors are dropped (`checkpoint` is not
    /// read); merged, the weights it changed are read again from
    /// `checkpoint` (the base checkpoint) and converted as the first load
    /// did. Returns the adapter removed, `None` when there was none.
    pub async fn remove_adapter<S: WeightSource>(
        &self,
        checkpoint: &Checkpoint<S>,
    ) -> Result<Option<AdapterReport>> {
        let Some(previous) = self.adapter() else {
            return Ok(None);
        };
        if previous.mode == AdapterMode::Unmerged {
            self.clear_unmerged_adapter()?;
            self.weights_version.fetch_add(1, Ordering::AcqRel);
            return Ok(Some(previous));
        }
        let restore: BTreeSet<String> = previous.modules.iter().cloned().collect();
        self.reload(checkpoint, &BTreeSet::new(), &restore, None)
            .await?;
        *self.adapter.borrow_mut() = None;
        Ok(Some(previous))
    }

    /// Rebuilds every linear layer holding a module of `merged` (through
    /// `merge`) or `restored` (as stored), then swaps them all in and
    /// invalidates every state.
    async fn reload<S: WeightSource>(
        &self,
        checkpoint: &Checkpoint<S>,
        merged: &BTreeSet<String>,
        restored: &BTreeSet<String>,
        merge: Option<&LoraMerge<'_>>,
    ) -> Result<()> {
        let transform = merge.map(|m| m as &dyn TensorTransform);
        let mut fresh = Vec::new();
        for linear in self.linears() {
            let touched = linear
                .parts()
                .iter()
                .any(|p| merged.contains(&p.name) || restored.contains(&p.name));
            if !touched {
                continue;
            }
            // `merge` claims the adapted parts only; the others are read as
            // stored, exactly like the first load.
            let mut parts = Vec::with_capacity(linear.parts().len());
            for part in linear.parts() {
                let name = format!("{}.weight", part.name);
                let host = checkpoint
                    .read_weight_with(&name, linear.format(), transform)
                    .await?;
                // Parts that keep some rows of their matrix (Qwen3.5's
                // query and gate halves of `q_proj`) select them again.
                parts.push(match &part.rows {
                    Some(rows) => host.gather_rows(rows)?,
                    None => host,
                });
            }
            let host = if parts.len() == 1 {
                parts.remove(0)
            } else {
                HostWeight::concat_rows(parts)?
            };
            let weight = self.backend().upload_weight(host).map_err(backend)?;
            fresh.push((linear, weight));
        }
        for (linear, weight) in fresh {
            drop(linear.replace_weight(weight)?);
        }
        self.weights_version.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

fn check_scale(scale: f32) -> Result<()> {
    if scale.is_finite() {
        Ok(())
    } else {
        Err(ModelError::State(format!(
            "adapter scale must be finite, got {scale}"
        )))
    }
}

impl<B: Backend> LanguageModel<B> {
    /// Applies a LoRA adapter; see [`TextModel::apply_adapter`]. `base` must
    /// serve the files the model was loaded from (the same directory,
    /// snapshot or source): with a merged adapter, the targeted matrices are
    /// read from it again (an unmerged one does not read it).
    pub async fn apply_adapter<S: WeightSource>(
        &self,
        base: S,
        adapter: &LoraAdapter,
        scale: f32,
    ) -> Result<AdapterReport> {
        if self.model.adapter_mode() == AdapterMode::Unmerged {
            let report = self.model.set_unmerged_adapter(adapter, scale)?;
            self.model.weights_version.fetch_add(1, Ordering::AcqRel);
            return Ok(report);
        }
        let checkpoint = Checkpoint::open(base).await?;
        self.model.apply_adapter(&checkpoint, adapter, scale).await
    }

    /// Removes the current adapter (reading the base weights from `base`
    /// again when it was merged); see [`TextModel::remove_adapter`].
    pub async fn remove_adapter<S: WeightSource>(&self, base: S) -> Result<Option<AdapterReport>> {
        let Some(previous) = self.model.adapter() else {
            return Ok(None);
        };
        if previous.mode == AdapterMode::Unmerged {
            self.model.clear_unmerged_adapter()?;
            self.model.weights_version.fetch_add(1, Ordering::AcqRel);
            return Ok(Some(previous));
        }
        let checkpoint = Checkpoint::open(base).await?;
        self.model.remove_adapter(&checkpoint).await
    }

    /// How adapters run on this model; see [`TextModel::adapter_mode`].
    pub fn adapter_mode(&self) -> AdapterMode {
        self.model.adapter_mode()
    }

    /// The adapter applied to the model, if any.
    pub fn adapter(&self) -> Option<AdapterReport> {
        self.model.adapter()
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use pollster::block_on;
    use serde_json::{Value, json};
    use webslm_core::lora::{ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE};
    use webslm_core::quant::{BlockQ8_0, QK};
    use webslm_core::{ChatMessage, FilesSource, WeightFormat};
    use webslm_cpu::CpuBackend;
    use webslm_ops::conformance::random;

    use super::*;
    use crate::tests::{
        forward_bits, lfm2_checkpoint, lfm3_checkpoint, llama_checkpoint, load_lm, max_diff,
        qwen3_5_checkpoint, safetensors,
    };
    use crate::{Activations, ForwardOptions, GenerateOptions, LoadOptions, Session};

    /// A random adapter of rank `rank` on `modules` of the checkpoint in
    /// `base`, with `config` as `adapter_config.json`.
    fn adapter_files(
        base: &FilesSource,
        modules: &[String],
        rank: usize,
        config: Value,
    ) -> FilesSource {
        let checkpoint = block_on(Checkpoint::open(base)).unwrap();
        let mut tensors = Vec::new();
        for (i, module) in modules.iter().enumerate() {
            let shape = &checkpoint
                .require(&format!("{module}.weight"))
                .unwrap()
                .shape;
            let (out, inp) = (shape[0], shape[1]);
            let key = format!("base_model.model.{module}");
            let seed = 1000 + 2 * i as u64;
            tensors.push((
                format!("{key}.lora_A.weight"),
                vec![rank, inp],
                random(rank * inp, seed, 0.3),
            ));
            tensors.push((
                format!("{key}.lora_B.weight"),
                vec![out, rank],
                random(out * rank, seed + 1, 0.3),
            ));
        }
        let mut source = FilesSource::new();
        source.insert(ADAPTER_CONFIG_FILE, config.to_string());
        source.insert(ADAPTER_WEIGHTS_FILE, safetensors(&tensors));
        source
    }

    fn load_adapter(files: &FilesSource) -> LoraAdapter {
        block_on(LoraAdapter::load(files)).unwrap()
    }

    fn options(format: WeightFormat) -> LoadOptions {
        LoadOptions {
            weight_format: format,
            context_length: Some(64),
            ..LoadOptions::default()
        }
    }

    /// q/v of both layers (through a regex) and the MLP of layer 1.
    fn llama_adapter(base: &FilesSource) -> FilesSource {
        let modules: Vec<String> = (0..2)
            .flat_map(|l| {
                ["self_attn.q_proj", "self_attn.v_proj"].map(|m| format!("model.layers.{l}.{m}"))
            })
            .chain(
                ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
                    .map(|m| format!("model.layers.1.{m}")),
            )
            .collect();
        adapter_files(
            base,
            &modules,
            4,
            json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8,
                   "target_modules": r".*\.(self_attn\.(q|v)_proj|1\.mlp\.\w+_proj)"}),
        )
    }

    /// Every LFM2 linear of layers 1 (attention) and 2 (convolution), with
    /// rsLoRA scaling.
    fn lfm2_adapter(base: &FilesSource) -> FilesSource {
        let attention =
            ["q_proj", "k_proj", "v_proj", "out_proj"].map(|m| format!("self_attn.{m}"));
        let conv = ["in_proj", "out_proj"].map(|m| format!("conv.{m}"));
        let mlp = ["w1", "w2", "w3"].map(|m| format!("feed_forward.{m}"));
        let modules: Vec<String> = attention
            .iter()
            .chain(&mlp)
            .map(|m| format!("model.layers.1.{m}"))
            .chain(
                conv.iter()
                    .chain(&mlp)
                    .map(|m| format!("model.layers.2.{m}")),
            )
            .collect();
        adapter_files(
            base,
            &modules,
            2,
            json!({"r": 2, "lora_alpha": 16, "use_rslora": true, "layers_to_transform": [1, 2],
                   "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]}),
        )
    }

    /// LFM3's gated attention (layer 1, sliding) and convolution (layer 0).
    fn lfm3_adapter(base: &FilesSource) -> FilesSource {
        let modules: Vec<String> = ["q_proj", "v_proj", "gate_proj", "o_proj"]
            .map(|m| format!("model.layers.1.self_attn.{m}"))
            .into_iter()
            .chain(["model.layers.0.conv.in_proj".to_owned()])
            .collect();
        adapter_files(
            base,
            &modules,
            2,
            json!({"r": 2, "lora_alpha": 4, "layers_to_transform": [0, 1],
                   "target_modules": ["q_proj", "v_proj", "gate_proj", "o_proj", "in_proj"]}),
        )
    }

    /// Qwen3.5's gated query projection (its query and gate halves are
    /// separate parts of the stacked projection) and a Gated DeltaNet.
    fn qwen3_5_adapter(base: &FilesSource) -> FilesSource {
        let lm = "model.language_model.layers";
        let modules = vec![
            format!("{lm}.1.self_attn.q_proj"),
            format!("{lm}.1.self_attn.k_proj"),
            format!("{lm}.0.linear_attn.in_proj_qkv"),
            format!("{lm}.0.linear_attn.in_proj_z"),
            format!("{lm}.0.linear_attn.out_proj"),
        ];
        adapter_files(
            base,
            &modules,
            2,
            json!({"r": 2, "lora_alpha": 4, "layers_to_transform": [0, 1],
                   "target_modules": ["q_proj", "k_proj", "in_proj_qkv", "in_proj_z", "out_proj"]}),
        )
    }

    /// `(base, adapter, module of layer 0 for a second adapter, its short name)`.
    fn cases() -> Vec<(FilesSource, FilesSource, &'static str, &'static str)> {
        let llama = llama_checkpoint();
        let lfm2 = lfm2_checkpoint();
        let lfm3 = lfm3_checkpoint();
        let qwen3_5 = qwen3_5_checkpoint();
        let llama_adapter = llama_adapter(&llama);
        let lfm2_adapter = lfm2_adapter(&lfm2);
        let lfm3_adapter = lfm3_adapter(&lfm3);
        let qwen3_5_adapter = qwen3_5_adapter(&qwen3_5);
        vec![
            (
                llama,
                llama_adapter,
                "model.layers.0.mlp.down_proj",
                "down_proj",
            ),
            (lfm2, lfm2_adapter, "model.layers.0.feed_forward.w2", "w2"),
            (lfm3, lfm3_adapter, "model.layers.0.feed_forward.w2", "w2"),
            (
                qwen3_5,
                qwen3_5_adapter,
                "model.language_model.layers.0.mlp.down_proj",
                "down_proj",
            ),
        ]
    }

    /// Merges an adapter independently of [`LoraMerge`], summing in f64.
    struct NaiveMerge(LoraAdapter, f64);

    impl TensorTransform for NaiveMerge {
        fn applies_to(&self, name: &str) -> bool {
            name.strip_suffix(".weight")
                .is_some_and(|m| self.0.module(m).is_some())
        }

        fn apply(
            &self,
            name: &str,
            rows: usize,
            cols: usize,
            values: &mut [f32],
        ) -> webslm_core::Result<()> {
            let m = self
                .0
                .module(name.strip_suffix(".weight").unwrap())
                .unwrap();
            for o in 0..rows {
                for i in 0..cols {
                    let delta: f64 = (0..m.rank)
                        .map(|k| f64::from(m.b[o * m.rank + k]) * f64::from(m.a[k * cols + i]))
                        .sum();
                    values[o * cols + i] += (delta * m.scaling * self.1) as f32;
                }
            }
            Ok(())
        }
    }

    fn logits(lm: &LanguageModel<CpuBackend>) -> Vec<f32> {
        let mut state = lm.model.new_state().unwrap();
        block_on(lm.model.forward(&mut state, &[5, 77, 200, 13, 42], 0)).unwrap()
    }

    const MODES: [AdapterMode; 2] = [AdapterMode::Unmerged, AdapterMode::Merged];

    /// Both modes compute what an independent merge in f64 gives, on every
    /// architecture (stacked projections, Qwen3.5's gated query split in
    /// two parts of one module, convolutions, DeltaNets).
    #[test]
    fn both_modes_match_a_reference_implementation() {
        for (base, files, _, _) in cases() {
            let adapter = Arc::new(load_adapter(&files));
            let base_lm = load_lm(&base, options(WeightFormat::F32));
            let reference = load_lm(
                &base,
                LoadOptions {
                    transform: Some(Rc::new(NaiveMerge((*adapter).clone(), 0.5))),
                    ..options(WeightFormat::F32)
                },
            );
            let expected = logits(&reference);
            for mode in MODES {
                let lm = load_lm(
                    &base,
                    LoadOptions {
                        adapter: Some(AdapterOptions::new(Arc::clone(&adapter)).with_scale(0.5)),
                        adapter_mode: mode,
                        ..options(WeightFormat::F32)
                    },
                );
                let report = lm.adapter().unwrap();
                assert_eq!(report.modules.len(), adapter.modules().len());
                assert_eq!((report.scale, report.rank), (0.5, adapter.max_rank()));
                assert_eq!((report.mode, lm.adapter_mode()), (mode, mode));
                let ours = logits(&lm);
                let diff = max_diff(&ours, &expected);
                assert!(diff < 1e-4, "{mode}: {diff}");
                assert!(
                    max_diff(&ours, &logits(&base_lm)) > 1e-2,
                    "the adapter changes the logits"
                );
            }
        }
    }

    /// `base` with every matrix quantized and dequantized in `Q8_0` blocks:
    /// the f32 checkpoint of a `Q8_0` model.
    fn q8_exact(base: &FilesSource) -> FilesSource {
        let checkpoint = block_on(Checkpoint::open(base)).unwrap();
        let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = checkpoint
            .tensor_names()
            .map(|name| {
                let shape = checkpoint.require(name).unwrap().shape.clone();
                let mut values = block_on(checkpoint.read_f32(name)).unwrap();
                if shape.len() == 2 && shape[1].is_multiple_of(QK) {
                    for block in values.as_chunks_mut::<QK>().0 {
                        BlockQ8_0::quantize(block).dequantize(block);
                    }
                }
                (name.to_owned(), shape, values)
            })
            .collect();
        let mut source = base.clone();
        source.insert("model.safetensors", safetensors(&tensors));
        source
    }

    /// Issue #44: on `Q8_0`-exact weights, `Q8_0` with f32 activations and
    /// an unmerged adapter gives the logits of f32 weights with the same
    /// adapter, bit for bit (the same f32 kernels on the same values, then
    /// the same delta), fast and deterministic kernels alike. Merged, the
    /// adapted matrices are quantized again and leave the f32 reference.
    #[test]
    fn unmerged_q8_with_f32_activations_is_f32_with_the_adapter() {
        for (base, files, _, _) in cases() {
            let base = q8_exact(&base);
            let adapter = Arc::new(load_adapter(&files));
            for deterministic in [false, true] {
                let run = |format, activations, mode| {
                    let lm = load_lm(
                        &base,
                        LoadOptions {
                            activations,
                            deterministic,
                            adapter: Some(AdapterOptions::new(Arc::clone(&adapter))),
                            adapter_mode: mode,
                            ..options(format)
                        },
                    );
                    forward_bits(&lm.model)
                };
                let f32 = run(
                    WeightFormat::F32,
                    Activations::Quantized,
                    AdapterMode::Unmerged,
                );
                let q8 = run(WeightFormat::Q8_0, Activations::F32, AdapterMode::Unmerged);
                assert!(q8 == f32, "deterministic={deterministic}");
                let f32_merged = run(
                    WeightFormat::F32,
                    Activations::Quantized,
                    AdapterMode::Merged,
                );
                let q8_merged = run(WeightFormat::Q8_0, Activations::F32, AdapterMode::Merged);
                assert!(q8_merged != f32_merged, "deterministic={deterministic}");
                // Merged and unmerged f32 differ by rounding only.
                let as_f32 = |bits: &[u32]| -> Vec<f32> {
                    bits.iter().map(|&b| f32::from_bits(b)).collect()
                };
                let diff = max_diff(&as_f32(&f32), &as_f32(&f32_merged));
                assert!(diff < 1e-4, "{diff}");
            }
        }
    }

    /// An unmerged adapter is applied and removed without reading the base
    /// checkpoint.
    #[test]
    fn unmerged_adapters_do_not_read_the_base() {
        let base = llama_checkpoint();
        let adapter = load_adapter(&llama_adapter(&base));
        let lm = load_lm(&base, options(WeightFormat::Q4_0_16));
        let plain = forward_bits(&lm.model);
        let empty = FilesSource::new();
        let report = block_on(lm.apply_adapter(&empty, &adapter, 1.0)).unwrap();
        assert_eq!(report.mode, AdapterMode::Unmerged);
        assert!(forward_bits(&lm.model) != plain);
        assert!(lm.model.linears().iter().any(|l| l.has_lora()));
        block_on(lm.remove_adapter(&empty)).unwrap().unwrap();
        assert!(forward_bits(&lm.model) == plain);
        assert!(lm.model.linears().iter().all(|l| !l.has_lora()));
        // Merged, the base is read again.
        let lm = load_lm(
            &base,
            LoadOptions {
                adapter_mode: AdapterMode::Merged,
                ..options(WeightFormat::Q4_0_16)
            },
        );
        assert!(block_on(lm.apply_adapter(&empty, &adapter, 1.0)).is_err());
    }

    #[test]
    fn parses_adapter_modes() {
        for mode in MODES {
            assert_eq!(mode.as_str().parse::<AdapterMode>(), Ok(mode));
            assert_eq!(mode.to_string(), mode.as_str());
        }
        assert_eq!("Merged".parse::<AdapterMode>(), Ok(AdapterMode::Merged));
        assert!("auto".parse::<AdapterMode>().is_err());
        assert_eq!(AdapterMode::default(), AdapterMode::Unmerged);
    }

    #[test]
    fn apply_remove_and_swap_are_exact() {
        for mode in MODES {
            apply_remove_and_swap_are_exact_in(mode);
        }
    }

    fn apply_remove_and_swap_are_exact_in(mode: AdapterMode) {
        let options = |format| LoadOptions {
            adapter_mode: mode,
            ..options(format)
        };
        for (base, files, other_module, other_target) in cases() {
            let first = Arc::new(load_adapter(&files));
            // A second adapter, on a module the first does not touch.
            let second_modules = vec![other_module.to_owned()];
            let second = adapter_files(
                &base,
                &second_modules,
                3,
                json!({"r": 3, "lora_alpha": 3, "target_modules": [other_target], "layers_to_transform": 0}),
            );
            let second = Arc::new(load_adapter(&second));

            for format in WeightFormat::ALL {
                let lm = load_lm(&base, options(format));
                let plain = forward_bits(&lm.model);
                assert!(lm.adapter().is_none());

                let report = block_on(lm.apply_adapter(&base, &first, 1.0)).unwrap();
                let expected: Vec<String> = first.modules().keys().cloned().collect();
                assert_eq!(report.modules, expected);
                let with_first = forward_bits(&lm.model);
                assert_ne!(with_first, plain, "{format}");
                // The same as merging at load.
                let at_load = load_lm(
                    &base,
                    LoadOptions {
                        adapter: Some(AdapterOptions::new(Arc::clone(&first))),
                        ..options(format)
                    },
                );
                assert_eq!(forward_bits(&at_load.model), with_first, "{format}");

                // Swap: the first adapter's modules come back as loaded.
                block_on(lm.apply_adapter(&base, &second, 2.0)).unwrap();
                let swapped = load_lm(
                    &base,
                    LoadOptions {
                        adapter: Some(AdapterOptions::new(Arc::clone(&second)).with_scale(2.0)),
                        ..options(format)
                    },
                );
                assert_eq!(
                    forward_bits(&lm.model),
                    forward_bits(&swapped.model),
                    "{format}"
                );
                assert_eq!(lm.adapter().unwrap().modules, second_modules);

                // Remove: bit-identical to the base.
                let removed = block_on(lm.remove_adapter(&base)).unwrap().unwrap();
                assert_eq!(removed.scale, 2.0);
                assert_eq!(forward_bits(&lm.model), plain, "{format}");
                assert!(block_on(lm.remove_adapter(&base)).unwrap().is_none());

                // An adapter merged at load is removed the same way.
                block_on(at_load.remove_adapter(&base)).unwrap();
                assert_eq!(forward_bits(&at_load.model), plain, "{format}");
            }
        }
    }

    #[test]
    fn failed_applies_leave_the_model_unchanged() {
        for mode in MODES {
            failed_applies_leave_the_model_unchanged_in(mode);
        }
    }

    fn failed_applies_leave_the_model_unchanged_in(mode: AdapterMode) {
        let options = |format| LoadOptions {
            adapter_mode: mode,
            ..options(format)
        };
        let base = llama_checkpoint();
        let lm = load_lm(&base, options(WeightFormat::Q8_0));
        let plain = forward_bits(&lm.model);
        // The config targets q_proj in both layers; the weights cover one.
        let modules = vec!["model.layers.0.self_attn.q_proj".to_owned()];
        let mut files = adapter_files(
            &base,
            &modules,
            2,
            json!({"r": 2, "target_modules": ["q_proj"]}),
        );
        let bad = load_adapter(&files);
        let err = block_on(lm.apply_adapter(&base, &bad, 1.0)).unwrap_err();
        assert!(err.to_string().contains("without weights"), "{err}");
        files.insert(
            ADAPTER_CONFIG_FILE,
            json!({"r": 2, "target_modules": ["q_proj"], "layers_to_transform": [0]}).to_string(),
        );
        let good = load_adapter(&files);
        if mode == AdapterMode::Merged {
            // A base source without the weights.
            assert!(block_on(lm.apply_adapter(&FilesSource::new(), &good, 1.0)).is_err());
        }
        assert!(block_on(lm.apply_adapter(&base, &good, f32::NAN)).is_err());
        assert!(lm.adapter().is_none());
        assert_eq!(forward_bits(&lm.model), plain);
        // A failed swap keeps the adapter applied before.
        let report = block_on(lm.apply_adapter(&base, &good, 1.0)).unwrap();
        let adapted = forward_bits(&lm.model);
        assert!(block_on(lm.apply_adapter(&base, &bad, 1.0)).is_err());
        assert_eq!(lm.adapter(), Some(report));
        assert_eq!(forward_bits(&lm.model), adapted);
        // At load, an adapter that does not fit fails the load.
        let result = block_on(LanguageModel::load(
            &base,
            CpuBackend,
            &LoadOptions {
                adapter: Some(AdapterOptions::new(bad)),
                ..options(WeightFormat::Q8_0)
            },
        ));
        assert!(result.is_err());
    }

    /// Logits of a prefill and two decode steps, as raw bits, on any
    /// backend.
    #[cfg(not(target_arch = "wasm32"))]
    fn logits_bits<B: Backend>(model: &TextModel<B>) -> Vec<u32> {
        let mut state = model.new_state().unwrap();
        let mut out = block_on(model.forward(&mut state, &[5, 77, 200, 13], 0)).unwrap();
        out.extend(block_on(model.forward(&mut state, &[42], 4)).unwrap());
        out.extend(block_on(model.forward(&mut state, &[9], 5)).unwrap());
        out.iter().map(|v| v.to_bits()).collect()
    }

    /// The same on the GPU backend: re-uploaded weights, exact removal.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn apply_and_remove_on_the_gpu() {
        use webslm_gpu::GpuBackend;
        let gpu = || match block_on(GpuBackend::new()) {
            Ok(gpu) => Some(gpu),
            Err(e) => {
                eprintln!("SKIPPED: no GPU ({e})");
                None
            }
        };
        for (base, files, _, _) in cases() {
            let adapter = Arc::new(load_adapter(&files));
            for (mode, format) in MODES.into_iter().flat_map(|m| {
                [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_0_16].map(|f| (m, f))
            }) {
                let options = LoadOptions {
                    adapter_mode: mode,
                    ..options(format)
                };
                let Some(backend) = gpu() else { return };
                let lm = block_on(LanguageModel::load(&base, backend, &options)).unwrap();
                let plain = logits_bits(&lm.model);
                block_on(lm.apply_adapter(&base, &adapter, 1.0)).unwrap();
                let applied = logits_bits(&lm.model);
                assert_ne!(applied, plain, "{mode} {format}");
                let Some(backend) = gpu() else { return };
                let at_load = block_on(LanguageModel::load(
                    &base,
                    backend,
                    &LoadOptions {
                        adapter: Some(AdapterOptions::new(Arc::clone(&adapter))),
                        ..options.clone()
                    },
                ))
                .unwrap();
                assert_eq!(logits_bits(&at_load.model), applied, "{mode} {format}");
                block_on(lm.remove_adapter(&base)).unwrap();
                assert_eq!(logits_bits(&lm.model), plain, "{mode} {format}");
            }
        }
    }

    /// On the GPU, the unmerged delta of `Q8_0`-exact weights stays within
    /// f32 rounding of f32 weights with the same adapter (the GPU's `Q8_0`
    /// and f32 kernels sum in other orders, so not bit for bit), where the
    /// merged adapter, quantized again, moves further.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn unmerged_q8_matches_f32_with_the_adapter_on_the_gpu() {
        use webslm_gpu::GpuBackend;
        for (base, files, _, _) in cases() {
            let base = q8_exact(&base);
            let adapter = Arc::new(load_adapter(&files));
            let run = |format, mode| -> Option<Vec<f32>> {
                let backend = match block_on(GpuBackend::new()) {
                    Ok(gpu) => gpu,
                    Err(e) => {
                        eprintln!("SKIPPED: no GPU ({e})");
                        return None;
                    }
                };
                let options = LoadOptions {
                    adapter: Some(AdapterOptions::new(Arc::clone(&adapter))),
                    adapter_mode: mode,
                    activations: Activations::F32,
                    ..options(format)
                };
                let lm = block_on(LanguageModel::load(&base, backend, &options)).unwrap();
                Some(
                    logits_bits(&lm.model)
                        .into_iter()
                        .map(f32::from_bits)
                        .collect(),
                )
            };
            let Some(f32) = run(WeightFormat::F32, AdapterMode::Unmerged) else {
                return;
            };
            let q8 = run(WeightFormat::Q8_0, AdapterMode::Unmerged).unwrap();
            let unmerged = max_diff(&q8, &f32);
            assert!(unmerged < 1e-4, "{unmerged}");
            let q8_merged = run(WeightFormat::Q8_0, AdapterMode::Merged).unwrap();
            let merged = max_diff(&q8_merged, &f32);
            assert!(
                merged > 10.0 * unmerged,
                "merged {merged}, unmerged {unmerged}"
            );
        }
    }

    #[test]
    fn states_go_stale_when_the_weights_change() {
        let base = llama_checkpoint();
        let adapter = load_adapter(&llama_adapter(&base));
        let lm = load_lm(&base, options(WeightFormat::F32));
        let messages = [ChatMessage::new("user", "hello there")];
        let greedy = GenerateOptions {
            max_new_tokens: 4,
            ignore_stop_tokens: true,
            ..GenerateOptions::default()
        };
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        block_on(session.generate(&messages, greedy.clone(), |_| {})).unwrap();
        assert!(!session.is_empty());

        block_on(lm.apply_adapter(&base, &adapter, 1.0)).unwrap();
        assert!(session.state().is_stale());
        assert_eq!(session.len(), 0);
        // The next turn starts over, with the adapter.
        let after = block_on(session.generate(&messages, greedy.clone(), |_| {})).unwrap();
        assert_eq!(after.stats.reused_tokens, 0);
        assert!(!session.state().is_stale());
        let mut fresh = Session::new(Rc::clone(&lm)).unwrap();
        let expected = block_on(fresh.generate(&messages, greedy, |_| {})).unwrap();
        assert_eq!(after.tokens, expected.tokens);
    }

    #[test]
    fn stale_states_are_not_copied() {
        let base = llama_checkpoint();
        let adapter = load_adapter(&llama_adapter(&base));
        let lm = load_lm(&base, options(WeightFormat::F32));
        let prefix = [3u32, 14, 15, 92];
        let continuations = vec![vec![65u32, 35], vec![89]];
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        block_on(session.score(&prefix, &ForwardOptions::default())).unwrap();
        let snapshot = session.snapshot().unwrap();
        assert!(session.fork().is_ok());

        block_on(lm.apply_adapter(&base, &adapter, 1.0)).unwrap();
        // Copies of caches computed with the old weights are refused.
        assert!(session.fork().is_err());
        assert!(session.snapshot().is_err());
        assert!(session.restore(&snapshot).is_err());
        // Scoring starts over with the new weights.
        let scores = block_on(session.score_continuations(&prefix, &continuations)).unwrap();
        let mut fresh = Session::new(Rc::clone(&lm)).unwrap();
        let expected = block_on(fresh.score_continuations(&prefix, &continuations)).unwrap();
        assert_eq!(scores, expected);
        assert!(session.fork().is_ok());
    }
}
