//! LoRA adapters on a loaded model: apply, swap and remove.
//!
//! An adapter is merged into the weight matrices it targets,
//! `W' = W + scaling · scale · B·A`, in f32 and before the matrix is
//! converted to the model's weight format, so decoding runs at the speed of
//! the base model. Merging needs the base weights in full precision, so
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
use std::sync::Arc;
use std::sync::atomic::Ordering;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::lora::LinearInfo;
use webslm_core::{HostWeight, LoraAdapter, LoraMerge, TensorTransform, WeightSource};
use webslm_ops::Backend;

use crate::error::{ModelError, Result, backend};
use crate::session::LanguageModel;
use crate::text::TextModel;

/// A LoRA adapter to merge at load ([`crate::LoadOptions::adapter`]).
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
    /// Modules whose weights were merged, sorted (e.g.
    /// `model.layers.0.self_attn.q_proj`).
    pub modules: Vec<String>,
    /// The scale the adapter was applied with.
    pub scale: f32,
    /// Largest rank over the adapted modules.
    pub rank: usize,
    /// `base_model_name_or_path` from `adapter_config.json`, when set.
    pub base_model: Option<String>,
}

impl AdapterReport {
    fn new(adapter: &LoraAdapter, modules: Vec<String>, scale: f32) -> Self {
        Self {
            modules,
            scale,
            rank: adapter.max_rank(),
            base_model: adapter.config().base_model.clone(),
        }
    }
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
        Ok(AdapterReport::new(&options.adapter, modules, options.scale))
    }

    /// Merges `adapter` into the weights, its delta multiplied by `scale`,
    /// replacing the adapter applied before (if any). `checkpoint` must be
    /// the base checkpoint the model was loaded from: the targeted matrices
    /// are read from it again, merged in f32 and converted to the format
    /// they were loaded in.
    ///
    /// Fails, leaving the model unchanged, when the adapter does not fit
    /// the model (see [`LoraAdapter::plan`]) or a read fails.
    pub async fn apply_adapter<S: WeightSource>(
        &self,
        checkpoint: &Checkpoint<S>,
        adapter: &LoraAdapter,
        scale: f32,
    ) -> Result<AdapterReport> {
        if !scale.is_finite() {
            return Err(ModelError::State(format!(
                "adapter scale must be finite, got {scale}"
            )));
        }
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
        let report = AdapterReport::new(adapter, planned.into_iter().collect(), scale);
        *self.adapter.borrow_mut() = Some(report.clone());
        Ok(report)
    }

    /// Restores the weights the current adapter changed, reading them again
    /// from `checkpoint` (the base checkpoint) and converting them as the
    /// first load did: the model then gives exactly the logits of the base.
    /// Returns the adapter removed, `None` when there was none.
    pub async fn remove_adapter<S: WeightSource>(
        &self,
        checkpoint: &Checkpoint<S>,
    ) -> Result<Option<AdapterReport>> {
        let Some(previous) = self.adapter() else {
            return Ok(None);
        };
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

impl<B: Backend> LanguageModel<B> {
    /// Merges a LoRA adapter into the weights; see
    /// [`TextModel::apply_adapter`]. `base` must serve the files the model
    /// was loaded from (the same directory, snapshot or source): the
    /// targeted matrices are read from it again.
    pub async fn apply_adapter<S: WeightSource>(
        &self,
        base: S,
        adapter: &LoraAdapter,
        scale: f32,
    ) -> Result<AdapterReport> {
        let checkpoint = Checkpoint::open(base).await?;
        self.model.apply_adapter(&checkpoint, adapter, scale).await
    }

    /// Removes the current adapter, reading the base weights from `base`
    /// again; see [`TextModel::remove_adapter`].
    pub async fn remove_adapter<S: WeightSource>(&self, base: S) -> Result<Option<AdapterReport>> {
        if self.model.adapter().is_none() {
            return Ok(None);
        }
        let checkpoint = Checkpoint::open(base).await?;
        self.model.remove_adapter(&checkpoint).await
    }

    /// The adapter merged into the weights, if any.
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
    use webslm_core::{ChatMessage, FilesSource, WeightFormat};
    use webslm_cpu::CpuBackend;
    use webslm_ops::conformance::random;

    use super::*;
    use crate::tests::{
        forward_bits, lfm2_checkpoint, lfm3_checkpoint, llama_checkpoint, load_lm, max_diff,
        qwen3_5_checkpoint, safetensors,
    };
    use crate::{ForwardOptions, GenerateOptions, LoadOptions, Session};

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

    #[test]
    fn merges_like_a_reference_implementation() {
        for (base, files, _, _) in cases() {
            let adapter = Arc::new(load_adapter(&files));
            let base_lm = load_lm(&base, options(WeightFormat::F32));
            let merged = load_lm(
                &base,
                LoadOptions {
                    adapter: Some(AdapterOptions::new(Arc::clone(&adapter)).with_scale(0.5)),
                    ..options(WeightFormat::F32)
                },
            );
            let reference = load_lm(
                &base,
                LoadOptions {
                    transform: Some(Rc::new(NaiveMerge((*adapter).clone(), 0.5))),
                    ..options(WeightFormat::F32)
                },
            );
            let report = merged.adapter().unwrap();
            assert_eq!(report.modules.len(), adapter.modules().len());
            assert_eq!((report.scale, report.rank), (0.5, adapter.max_rank()));
            let ours = logits(&merged);
            let diff = max_diff(&ours, &logits(&reference));
            assert!(diff < 1e-4, "{diff}");
            assert!(
                max_diff(&ours, &logits(&base_lm)) > 1e-2,
                "the adapter changes the logits"
            );
        }
    }

    #[test]
    fn apply_remove_and_swap_are_exact() {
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
        // A base source without the weights.
        assert!(block_on(lm.apply_adapter(&FilesSource::new(), &good, 1.0)).is_err());
        assert!(block_on(lm.apply_adapter(&base, &good, f32::NAN)).is_err());
        assert!(lm.adapter().is_none());
        assert_eq!(forward_bits(&lm.model), plain);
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
            for format in [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_0_16] {
                let Some(backend) = gpu() else { return };
                let lm = block_on(LanguageModel::load(&base, backend, &options(format))).unwrap();
                let plain = logits_bits(&lm.model);
                block_on(lm.apply_adapter(&base, &adapter, 1.0)).unwrap();
                let applied = logits_bits(&lm.model);
                assert_ne!(applied, plain, "{format}");
                let Some(backend) = gpu() else { return };
                let at_load = block_on(LanguageModel::load(
                    &base,
                    backend,
                    &LoadOptions {
                        adapter: Some(AdapterOptions::new(Arc::clone(&adapter))),
                        ..options(format)
                    },
                ))
                .unwrap();
                assert_eq!(logits_bits(&at_load.model), applied, "{format}");
                block_on(lm.remove_adapter(&base)).unwrap();
                assert_eq!(logits_bits(&lm.model), plain, "{format}");
            }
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
