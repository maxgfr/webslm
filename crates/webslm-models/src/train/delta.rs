//! What training changes: the trained matrices, and their export as a
//! PEFT LoRA adapter or as dense tensors.

use std::collections::BTreeMap;

use serde_json::{Value, json};
use webslm_core::LoraAdapter;
use webslm_core::lora::{ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE, LoraModule};

use crate::error::{ModelError, Result};

/// The trained values of one adapted linear layer.
#[derive(Debug, Clone, PartialEq)]
pub enum DeltaValues {
    /// LoRA factors: the layer becomes `W + scaling · B·A`.
    Lora {
        /// `lora_A`, row-major `[rank, in_features]`.
        a: Vec<f32>,
        /// `lora_B`, row-major `[out_features, rank]`.
        b: Vec<f32>,
        /// Rank.
        rank: usize,
        /// `alpha / rank`.
        scaling: f32,
    },
    /// A dense delta: the layer becomes `W + ΔW`, row-major `[out_features,
    /// in_features]`.
    Dense(Vec<f32>),
}

/// The change of one linear layer.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaMatrix {
    /// Module name, e.g. `"model.layers.4.mlp.gate_proj"`.
    pub module: String,
    /// Rows of the weight.
    pub out_features: usize,
    /// Columns of the weight.
    pub in_features: usize,
    /// The trained values.
    pub values: DeltaValues,
}

impl DeltaMatrix {
    /// `ΔW` (`[out_features, in_features]`): `scaling · B·A`, or the dense
    /// delta.
    pub fn dense(&self) -> Vec<f32> {
        match &self.values {
            DeltaValues::Dense(d) => d.clone(),
            DeltaValues::Lora {
                a,
                b,
                rank,
                scaling,
            } => {
                let module = LoraModule {
                    a: a.clone(),
                    b: b.clone(),
                    rank: *rank,
                    in_features: self.in_features,
                    out_features: self.out_features,
                    scaling: f64::from(*scaling),
                };
                let mut w = vec![0f32; self.out_features * self.in_features];
                module.merge_into(&mut w, 1.0);
                w
            }
        }
    }
}

/// Everything a training run changed (see [`crate::train::Trainer::delta`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Delta {
    /// One entry per adapted linear layer, in model order.
    pub matrices: Vec<DeltaMatrix>,
    /// `lora_alpha` of LoRA deltas.
    pub alpha: f32,
}

/// Serializes f32 tensors (`name → (shape, values)`) as a safetensors file
/// with optional `__metadata__`.
pub fn write_safetensors(
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    metadata: &BTreeMap<String, String>,
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        header.insert("__metadata__".to_owned(), json!(metadata));
    }
    let mut offset = 0usize;
    for (name, (shape, values)) in tensors {
        let end = offset + values.len() * 4;
        header.insert(
            name.clone(),
            json!({ "dtype": "F32", "shape": shape, "data_offsets": [offset, end] }),
        );
        offset = end;
    }
    let mut text = Value::Object(header).to_string().into_bytes();
    // The data starts on an 8-byte boundary (the header padded with spaces).
    while !(text.len()).is_multiple_of(8) {
        text.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + text.len() + offset);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(&text);
    for (_, values) in tensors.values() {
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn escape_regex(s: &str) -> String {
    s.chars()
        .flat_map(|c| {
            let special = ".^$*+?()[]{}|\\".contains(c);
            special
                .then_some('\\')
                .into_iter()
                .chain(std::iter::once(c))
        })
        .collect()
}

impl Delta {
    /// The delta as a PEFT LoRA adapter (`adapter_config.json`,
    /// `adapter_model.safetensors`), loadable by webslm (at any
    /// `adapterScale`: the model then computes `W + scale · ΔW`) and by
    /// `peft`.
    ///
    /// `target_modules` lists the full module names. LoRA deltas are
    /// written as trained. A dense delta `ΔW` is written as
    /// an exact LoRA factorization of full rank `r = min(out, in)` with an
    /// identity factor (`A = ΔW`, `B = I` when `out <= in`, otherwise `A =
    /// I`, `B = ΔW`) and scaling 1 (`rank_pattern` and `alpha_pattern` per
    /// module): `B·A` is `ΔW` bit for bit.
    pub fn to_peft(&self, base_model: Option<&str>) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.matrices.is_empty() {
            return Err(ModelError::InvalidTraining("the delta is empty".to_owned()));
        }
        let lora = matches!(self.matrices[0].values, DeltaValues::Lora { .. });
        let mut tensors = BTreeMap::new();
        let mut rank_pattern = serde_json::Map::new();
        let mut alpha_pattern = serde_json::Map::new();
        let mut targets = std::collections::BTreeSet::new();
        let mut default_rank = 0;
        for m in &self.matrices {
            let (a, b, rank) = match &m.values {
                DeltaValues::Lora { a, b, rank, .. } => (a.clone(), b.clone(), *rank),
                DeltaValues::Dense(d) => {
                    let r = m.out_features.min(m.in_features);
                    let identity = |n: usize| {
                        let mut i = vec![0f32; n * n];
                        (0..n).for_each(|k| i[k * n + k] = 1.0);
                        i
                    };
                    let key = escape_regex(&m.module);
                    rank_pattern.insert(key.clone(), json!(r));
                    alpha_pattern.insert(key, json!(r));
                    if m.out_features <= m.in_features {
                        (d.clone(), identity(r), r)
                    } else {
                        (identity(r), d.clone(), r)
                    }
                }
            };
            default_rank = default_rank.max(rank);
            let key = format!("base_model.model.{}", m.module);
            tensors.insert(
                format!("{key}.lora_A.weight"),
                (vec![rank, m.in_features], a),
            );
            tensors.insert(
                format!("{key}.lora_B.weight"),
                (vec![m.out_features, rank], b),
            );
            targets.insert(m.module.clone());
        }
        let (r, alpha) = if lora {
            let rank = match &self.matrices[0].values {
                DeltaValues::Lora { rank, .. } => *rank,
                DeltaValues::Dense(_) => 0,
            };
            (rank, self.alpha)
        } else {
            (default_rank, default_rank as f32)
        };
        let mut config = json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": r,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": false,
            "use_rslora": false,
            "use_dora": false,
            "init_lora_weights": true,
            "base_model_name_or_path": base_model,
            "target_modules": targets.into_iter().collect::<Vec<_>>(),
            "layers_to_transform": null,
            "layers_pattern": null,
            "rank_pattern": rank_pattern,
            "alpha_pattern": alpha_pattern,
            "modules_to_save": null,
        });
        if base_model.is_none()
            && let Some(object) = config.as_object_mut()
        {
            object.remove("base_model_name_or_path");
        }
        let mut metadata = BTreeMap::new();
        metadata.insert("format".to_owned(), "pt".to_owned());
        let weights = write_safetensors(&tensors, &metadata);
        let config = serde_json::to_vec_pretty(&config)
            .map_err(|e| ModelError::InvalidTraining(e.to_string()))?;
        Ok((config, weights))
    }

    /// The two files of [`Delta::to_peft`] by name.
    pub fn peft_files(&self, base_model: Option<&str>) -> Result<Vec<(String, Vec<u8>)>> {
        let (config, weights) = self.to_peft(base_model)?;
        Ok(vec![
            (ADAPTER_CONFIG_FILE.to_owned(), config),
            (ADAPTER_WEIGHTS_FILE.to_owned(), weights),
        ])
    }

    /// The dense deltas `ΔW` as a safetensors file, one `<module>.weight`
    /// tensor per adapted layer (`[out_features, in_features]`): the base
    /// checkpoint's tensor names, so `base + a · ΔW` is a per-tensor sum.
    pub fn to_dense_safetensors(&self) -> Vec<u8> {
        let tensors = self
            .matrices
            .iter()
            .map(|m| {
                (
                    format!("{}.weight", m.module),
                    (vec![m.out_features, m.in_features], m.dense()),
                )
            })
            .collect();
        let mut metadata = BTreeMap::new();
        metadata.insert("format".to_owned(), "pt".to_owned());
        metadata.insert("webslm".to_owned(), "delta".to_owned());
        write_safetensors(&tensors, &metadata)
    }

    /// The delta of a loaded PEFT adapter (to continue training it): LoRA
    /// factors as stored, scaling from its configuration.
    pub fn from_lora_adapter(adapter: &LoraAdapter) -> Self {
        let matrices = adapter
            .modules()
            .iter()
            .map(|(name, m)| DeltaMatrix {
                module: name.clone(),
                out_features: m.out_features,
                in_features: m.in_features,
                values: DeltaValues::Lora {
                    a: m.a.clone(),
                    b: m.b.clone(),
                    rank: m.rank,
                    scaling: m.scaling as f32,
                },
            })
            .collect();
        Self {
            matrices,
            alpha: adapter.config().lora_alpha as f32,
        }
    }
}
