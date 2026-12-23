//! PEFT LoRA adapters, read as published on the Hugging Face Hub.
//!
//! An adapter is two files next to each other:
//!
//! - `adapter_config.json`: `r`, `lora_alpha`, `target_modules` (a list of
//!   module names or a regular expression), `use_rslora`, and optionally
//!   `layers_to_transform` / `layers_pattern`, `exclude_modules`,
//!   `rank_pattern` and `alpha_pattern`;
//! - `adapter_model.safetensors`: `base_model.model.<module>.lora_A.weight`
//!   (`[r, in]`) and `…lora_B.weight` (`[out, r]`) for every adapted linear
//!   layer.
//!
//! [`LoraAdapter::load`] reads both from any [`WeightSource`];
//! [`LoraAdapter::plan`] checks the adapter against the linear layers of a
//! model (every adapted module must exist with the right shape, and every
//! module the configuration targets must have weights), and
//! [`LoraMerge`] merges `W' = W + scaling · scale · B·A` into the weights in
//! f32, before they are quantized, as a [`TensorTransform`].
//!
//! The scaling follows PEFT: `lora_alpha / r`, or `lora_alpha / sqrt(r)`
//! with `use_rslora`, per module after `rank_pattern` / `alpha_pattern`.
//! `fan_in_fan_out` is ignored, as PEFT does for `nn.Linear` layers (it only
//! applies to GPT-2 style `Conv1D` weights). DoRA, LoRA biases, trainable
//! `modules_to_save`, embedding adapters and `target_parameters` are
//! rejected.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use fancy_regex::Regex;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;

use crate::checkpoint::Checkpoint;
use crate::error::{Error, Result};
use crate::size::clamped;
use crate::source::WeightSource;
use crate::transform::TensorTransform;

/// Name of the adapter configuration file.
pub const ADAPTER_CONFIG_FILE: &str = "adapter_config.json";
/// Name of the adapter weights file.
pub const ADAPTER_WEIGHTS_FILE: &str = "adapter_model.safetensors";

/// Prefix PEFT gives every tensor of `adapter_model.safetensors`.
const KEY_PREFIX: &str = "base_model.model.";

fn adapter_error(message: impl Into<String>) -> Error {
    Error::Adapter(message.into())
}

fn config_error(reason: impl Into<String>) -> Error {
    Error::InvalidFile {
        file: ADAPTER_CONFIG_FILE.to_owned(),
        reason: reason.into(),
    }
}

/// Compiles a Python regular expression for a full match (`re.fullmatch`).
fn full_regex(pattern: &str, what: &str) -> Result<Regex> {
    anchored_regex(&format!(r"\A(?:{pattern})\z"), what)
}

fn anchored_regex(pattern: &str, what: &str) -> Result<Regex> {
    Regex::new(pattern).map_err(|e| config_error(format!("{what}: invalid pattern: {e}")))
}

fn is_match(regex: &Regex, text: &str) -> bool {
    // Backtracking limits only trip on pathological patterns; treat them as
    // no match rather than failing the whole adapter.
    regex.is_match(text).unwrap_or(false)
}

/// The modules a LoRA configuration adapts (`target_modules`, or
/// `exclude_modules`).
#[derive(Debug, Clone)]
pub enum ModuleSelector {
    /// Module names: a module matches when its full name is one of them or
    /// ends with `.<name>`.
    Names(Vec<String>),
    /// A regular expression the full module name must match entirely.
    Regex(String, Regex),
    /// Every linear layer except the output projection (`"all-linear"`).
    AllLinear,
}

impl ModuleSelector {
    fn parse(value: &Value, field: &str) -> Result<Option<Self>> {
        match value {
            Value::Null => Ok(None),
            Value::String(s) if s == "all-linear" && field == "target_modules" => {
                Ok(Some(Self::AllLinear))
            }
            Value::String(s) => Ok(Some(Self::Regex(s.clone(), full_regex(s, field)?))),
            Value::Array(items) => {
                let names = items
                    .iter()
                    .map(|v| {
                        v.as_str().map(str::to_owned).ok_or_else(|| {
                            config_error(format!("`{field}` must hold module names"))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((!names.is_empty()).then_some(Self::Names(names)))
            }
            _ => Err(config_error(format!(
                "`{field}` must be a list of module names or a regular expression"
            ))),
        }
    }

    /// Whether `module` matches, ignoring the layer filter.
    fn matches_name(&self, module: &str) -> bool {
        match self {
            Self::Names(names) => names.iter().any(|n| matches_suffix(module, n)),
            Self::Regex(_, regex) => is_match(regex, module),
            Self::AllLinear => !is_output_layer(module),
        }
    }
}

impl fmt::Display for ModuleSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Names(names) => write!(f, "{names:?}"),
            Self::Regex(pattern, _) => write!(f, "{pattern:?}"),
            Self::AllLinear => f.write_str("\"all-linear\""),
        }
    }
}

fn matches_suffix(module: &str, name: &str) -> bool {
    module == name
        || module
            .strip_suffix(name)
            .is_some_and(|rest| rest.ends_with('.'))
}

fn is_output_layer(module: &str) -> bool {
    module == "lm_head" || module.ends_with(".lm_head")
}

/// The parsed `adapter_config.json` of a LoRA adapter.
#[derive(Debug, Clone)]
pub struct LoraConfig {
    /// Default rank.
    pub r: usize,
    /// Default alpha.
    pub lora_alpha: f64,
    /// Modules to adapt.
    pub target_modules: ModuleSelector,
    /// Modules never adapted.
    pub exclude_modules: Option<ModuleSelector>,
    /// Scale by `alpha / sqrt(r)` instead of `alpha / r`.
    pub use_rslora: bool,
    /// Stored for reference; PEFT ignores it for linear layers, so does
    /// webslm.
    pub fan_in_fan_out: bool,
    /// Layer indices adapted (only with a list of `target_modules`).
    pub layers_to_transform: Option<Vec<usize>>,
    /// Name of the module list holding the layers (`"layers"`...).
    pub layers_pattern: Vec<String>,
    /// Per-module ranks, in file order: `(pattern, r)`.
    pub rank_pattern: Vec<(String, usize)>,
    /// Per-module alphas, in file order: `(pattern, alpha)`.
    pub alpha_pattern: Vec<(String, f64)>,
    /// `base_model_name_or_path`, when set.
    pub base_model: Option<String>,
    layer_regexes: Vec<Regex>,
    rank_regexes: Vec<Regex>,
    alpha_regexes: Vec<Regex>,
}

/// A JSON object read with its keys in file order (`serde_json::Map`
/// sorts them; PEFT tries patterns in insertion order).
#[derive(Default)]
struct OrderedObject(Vec<(String, Value)>);

impl<'de> serde::Deserialize<'de> for OrderedObject {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = OrderedObject;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, Value>()? {
                    entries.push((k, v));
                }
                Ok(OrderedObject(entries))
            }
        }
        deserializer.deserialize_map(V)
    }
}

/// The pattern objects of the configuration, keys in file order.
#[derive(serde::Deserialize, Default)]
struct Patterns {
    #[serde(default)]
    rank_pattern: Option<OrderedObject>,
    #[serde(default)]
    alpha_pattern: Option<OrderedObject>,
}

fn positive_rank(value: &Value, field: &str) -> Result<usize> {
    value
        .as_u64()
        .filter(|&r| r > 0)
        .map(clamped)
        .ok_or_else(|| config_error(format!("`{field}` must be a positive integer")))
}

fn finite_number(value: &Value, field: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|a| a.is_finite())
        .ok_or_else(|| config_error(format!("`{field}` must be a number")))
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::String(s) => !s.is_empty() && s != "none",
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        _ => true,
    }
}

impl LoraConfig {
    /// Parses `adapter_config.json`.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let fields: serde_json::Map<String, Value> =
            serde_json::from_slice(bytes).map_err(|e| config_error(e.to_string()))?;
        let patterns: Patterns =
            serde_json::from_slice(bytes).map_err(|e| config_error(e.to_string()))?;
        let get = |key: &str| fields.get(key).unwrap_or(&Value::Null);

        if let Some(kind) = get("peft_type").as_str()
            && kind != "LORA"
        {
            return Err(Error::Unsupported(format!(
                "`{kind}` adapters (only LoRA adapters are supported)"
            )));
        }
        for (field, what) in [
            ("use_dora", "DoRA adapters"),
            ("lora_bias", "LoRA adapters with a bias (`lora_bias`)"),
            ("modules_to_save", "adapters with `modules_to_save`"),
            ("target_parameters", "adapters with `target_parameters`"),
            ("layer_replication", "adapters with `layer_replication`"),
            ("alora_invocation_tokens", "activated LoRA (aLoRA) adapters"),
        ] {
            if truthy(get(field)) {
                return Err(Error::Unsupported(what.to_owned()));
            }
        }
        if let Some(bias) = get("bias").as_str()
            && bias != "none"
        {
            return Err(Error::Unsupported(format!(
                "adapters that train base biases (`bias: \"{bias}\"`)"
            )));
        }

        let r = match get("r") {
            Value::Null => 8,
            v => positive_rank(v, "r")?,
        };
        let lora_alpha = match get("lora_alpha") {
            Value::Null => 8.0,
            v => finite_number(v, "lora_alpha")?,
        };
        let target_modules = ModuleSelector::parse(get("target_modules"), "target_modules")?
            .ok_or_else(|| config_error("`target_modules` is not set"))?;
        let exclude_modules = ModuleSelector::parse(get("exclude_modules"), "exclude_modules")?;
        let flag = |field: &str| get(field).as_bool().unwrap_or(false);

        let layers_to_transform = match get("layers_to_transform") {
            Value::Null => None,
            v @ Value::Number(_) => Some(vec![positive_or_zero(v)?]),
            Value::Array(items) => {
                let layers = items
                    .iter()
                    .map(positive_or_zero)
                    .collect::<Result<Vec<_>>>()?;
                (!layers.is_empty()).then_some(layers)
            }
            _ => {
                return Err(config_error(
                    "`layers_to_transform` must be a layer index or a list of them",
                ));
            }
        };
        let layers_pattern = match get("layers_pattern") {
            Value::Null => Vec::new(),
            Value::String(s) if s.is_empty() => Vec::new(),
            Value::String(s) => vec![s.clone()],
            Value::Array(items) => items
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| config_error("`layers_pattern` must hold strings"))
                })
                .collect::<Result<_>>()?,
            _ => return Err(config_error("`layers_pattern` must be a string or a list")),
        };
        let layer_regexes = if layers_pattern.is_empty() {
            vec![anchored_regex(r"\A.*?\.[^.]*\.(\d+)\.", "layers_pattern")?]
        } else {
            layers_pattern
                .iter()
                .map(|p| {
                    anchored_regex(&format!(r"\A(?:.*?\.)?(?:{p})\.(\d+)\."), "layers_pattern")
                })
                .collect::<Result<_>>()?
        };

        let rank_pattern = patterns
            .rank_pattern
            .unwrap_or_default()
            .0
            .into_iter()
            .map(|(k, v)| Ok((k.clone(), positive_rank(&v, &format!("rank_pattern.{k}"))?)))
            .collect::<Result<Vec<_>>>()?;
        let alpha_pattern = patterns
            .alpha_pattern
            .unwrap_or_default()
            .0
            .into_iter()
            .map(|(k, v)| Ok((k.clone(), finite_number(&v, &format!("alpha_pattern.{k}"))?)))
            .collect::<Result<Vec<_>>>()?;
        let pattern_regex =
            |key: &str, field: &str| anchored_regex(&format!(r"\A(?:.*\.)?(?:{key})\z"), field);
        let rank_regexes = rank_pattern
            .iter()
            .map(|(k, _)| pattern_regex(k, "rank_pattern"))
            .collect::<Result<_>>()?;
        let alpha_regexes = alpha_pattern
            .iter()
            .map(|(k, _)| pattern_regex(k, "alpha_pattern"))
            .collect::<Result<_>>()?;

        Ok(Self {
            r,
            lora_alpha,
            target_modules,
            exclude_modules,
            use_rslora: flag("use_rslora"),
            fan_in_fan_out: flag("fan_in_fan_out"),
            layers_to_transform,
            layers_pattern,
            rank_pattern,
            alpha_pattern,
            base_model: get("base_model_name_or_path").as_str().map(str::to_owned),
            layer_regexes,
            rank_regexes,
            alpha_regexes,
        })
    }

    /// Whether the configuration adapts `module` (e.g.
    /// `"model.layers.3.self_attn.q_proj"`), following PEFT's
    /// `check_target_module_exists`.
    pub fn targets(&self, module: &str) -> bool {
        if let Some(exclude) = &self.exclude_modules
            && exclude.matches_name(module)
        {
            return false;
        }
        match &self.target_modules {
            ModuleSelector::Regex(_, regex) => is_match(regex, module),
            selector => {
                if !selector.matches_name(module) {
                    return false;
                }
                let Some(layers) = &self.layers_to_transform else {
                    return true;
                };
                self.layer_index(module)
                    .is_some_and(|index| layers.contains(&index))
            }
        }
    }

    /// The first numbered segment of `module`, as PEFT finds it.
    fn layer_index(&self, module: &str) -> Option<usize> {
        self.layer_regexes.iter().find_map(|regex| {
            regex
                .captures(module)
                .ok()
                .flatten()
                .and_then(|c| c.get(1))
                .and_then(|m| m.as_str().parse().ok())
        })
    }

    /// Rank of `module`, after `rank_pattern`.
    pub fn rank_for(&self, module: &str) -> usize {
        self.rank_regexes
            .iter()
            .zip(&self.rank_pattern)
            .find(|(regex, _)| is_match(regex, module))
            .map_or(self.r, |(_, (_, r))| *r)
    }

    /// Alpha of `module`, after `alpha_pattern`.
    pub fn alpha_for(&self, module: &str) -> f64 {
        self.alpha_regexes
            .iter()
            .zip(&self.alpha_pattern)
            .find(|(regex, _)| is_match(regex, module))
            .map_or(self.lora_alpha, |(_, (_, a))| *a)
    }

    /// `alpha / r` (or `alpha / sqrt(r)` with rsLoRA) for `module`.
    pub fn scaling_for(&self, module: &str) -> f64 {
        let r = self.rank_for(module) as f64;
        let alpha = self.alpha_for(module);
        if self.use_rslora {
            alpha / r.sqrt()
        } else {
            alpha / r
        }
    }
}

fn positive_or_zero(value: &Value) -> Result<usize> {
    value
        .as_u64()
        .map(clamped)
        .ok_or_else(|| config_error("`layers_to_transform` must hold layer indices"))
}

/// The low-rank factors of one adapted linear layer.
#[derive(Debug, Clone)]
pub struct LoraModule {
    /// `lora_A`, row-major `[rank, in_features]`.
    pub a: Vec<f32>,
    /// `lora_B`, row-major `[out_features, rank]`.
    pub b: Vec<f32>,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    /// `alpha / r` (or `alpha / sqrt(r)`), before the user scale.
    pub scaling: f64,
}

impl LoraModule {
    /// Adds `scale · scaling · B·A` to the row-major `[out, in]` matrix
    /// `weight`, in f32, row by row: `B·A` first, then the factor, like
    /// PEFT's `get_delta_weight`.
    pub fn merge_into(&self, weight: &mut [f32], scale: f32) {
        let factor = (self.scaling * f64::from(scale)) as f32;
        let cols = self.in_features;
        let mut delta = vec![0f32; cols];
        for (o, row) in weight.chunks_exact_mut(cols).enumerate() {
            delta.fill(0.0);
            for (k, a_row) in self.a.chunks_exact(cols).enumerate() {
                let b = self.b[o * self.rank + k];
                for (d, &a) in delta.iter_mut().zip(a_row) {
                    *d += b * a;
                }
            }
            for (w, &d) in row.iter_mut().zip(&delta) {
                *w += d * factor;
            }
        }
    }
}

/// A linear layer of a model, as [`LoraAdapter::plan`] sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearInfo<'a> {
    /// Module name, without `.weight` (e.g. `"model.layers.0.mlp.up_proj"`).
    pub name: &'a str,
    pub out_features: usize,
    pub in_features: usize,
}

/// A PEFT LoRA adapter: its configuration and the factors of every adapted
/// module.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    config: LoraConfig,
    /// Keyed by module name (e.g. `"model.layers.0.self_attn.q_proj"`).
    modules: BTreeMap<String, LoraModule>,
}

impl LoraAdapter {
    /// Reads `adapter_config.json` and `adapter_model.safetensors` from
    /// `source` (a Hub snapshot, a directory, files in memory...).
    pub async fn load<S: WeightSource>(source: S) -> Result<Self> {
        let config = match source.read(ADAPTER_CONFIG_FILE, None).await {
            Ok(bytes) => LoraConfig::from_slice(&bytes)?,
            Err(e) if e.is_not_found() => {
                return Err(adapter_error(format!(
                    "no {ADAPTER_CONFIG_FILE}: not a PEFT adapter"
                )));
            }
            Err(e) => return Err(e),
        };
        let checkpoint =
            match Checkpoint::open_files(source, vec![ADAPTER_WEIGHTS_FILE.to_owned()]).await {
                Ok(checkpoint) => checkpoint,
                Err(e) if e.is_not_found() => {
                    return Err(adapter_error(format!(
                        "no {ADAPTER_WEIGHTS_FILE} (adapters saved as .bin are not supported)"
                    )));
                }
                Err(e) => return Err(e),
            };

        // Group the tensors by module.
        let mut factors: BTreeMap<String, [Option<String>; 2]> = BTreeMap::new();
        for name in checkpoint.tensor_names() {
            let (module, slot) = split_key(name).ok_or_else(|| {
                adapter_error(format!(
                    "unsupported tensor `{name}` in {ADAPTER_WEIGHTS_FILE} (only lora_A / lora_B weights of linear layers are supported)"
                ))
            })?;
            factors.entry(module.to_owned()).or_default()[slot] = Some(name.to_owned());
        }
        if factors.is_empty() {
            return Err(adapter_error(format!("{ADAPTER_WEIGHTS_FILE} is empty")));
        }

        let mut modules = BTreeMap::new();
        for (module, [a_name, b_name]) in factors {
            let (Some(a_name), Some(b_name)) = (a_name, b_name) else {
                return Err(adapter_error(format!(
                    "`{module}` has only one of lora_A and lora_B"
                )));
            };
            let shape = |name: &str| -> Result<(usize, usize)> {
                match checkpoint.require(name)?.shape[..] {
                    [rows, cols] => Ok((rows, cols)),
                    ref other => Err(adapter_error(format!(
                        "`{name}` has shape {other:?}, expected a matrix"
                    ))),
                }
            };
            let (rank, in_features) = shape(&a_name)?;
            let (out_features, b_rank) = shape(&b_name)?;
            if rank != b_rank || rank == 0 {
                return Err(adapter_error(format!(
                    "`{module}`: lora_A has rank {rank}, lora_B rank {b_rank}"
                )));
            }
            let expected = config.rank_for(&module);
            if rank != expected {
                return Err(adapter_error(format!(
                    "`{module}`: {ADAPTER_CONFIG_FILE} gives rank {expected}, the weights have rank {rank}"
                )));
            }
            let a = checkpoint.read_f32(&a_name).await?;
            let b = checkpoint.read_f32(&b_name).await?;
            let scaling = config.scaling_for(&module);
            modules.insert(
                module,
                LoraModule {
                    a,
                    b,
                    rank,
                    in_features,
                    out_features,
                    scaling,
                },
            );
        }
        Ok(Self { config, modules })
    }

    /// Builds an adapter from parts (tests, adapters made in memory).
    pub fn from_parts(config: LoraConfig, modules: BTreeMap<String, LoraModule>) -> Self {
        Self { config, modules }
    }

    /// The configuration.
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    /// The adapted modules, by name.
    pub fn modules(&self) -> &BTreeMap<String, LoraModule> {
        &self.modules
    }

    /// The factors of `module`, if the adapter has them.
    pub fn module(&self, module: &str) -> Option<&LoraModule> {
        self.modules.get(module)
    }

    /// Largest rank over the adapted modules.
    pub fn max_rank(&self) -> usize {
        self.modules.values().map(|m| m.rank).max().unwrap_or(0)
    }

    /// Checks the adapter against the linear layers of a model and returns
    /// the modules it changes. Fails when:
    ///
    /// - an adapted module is not a linear layer of the model, or its
    ///   factors do not fit the layer's shape;
    /// - the configuration targets a layer the weights do not cover (an
    ///   adapter for another base model), or the weights cover a layer the
    ///   configuration does not target;
    /// - a name in a `target_modules` list matches no linear layer at all.
    pub fn plan(&self, linears: &[LinearInfo<'_>]) -> Result<Vec<String>> {
        let by_name: BTreeMap<&str, &LinearInfo<'_>> =
            linears.iter().map(|l| (l.name, l)).collect();

        let mut unknown = Vec::new();
        for (name, module) in &self.modules {
            match by_name.get(name.as_str()) {
                None => unknown.push(name.as_str()),
                Some(linear) => {
                    if linear.out_features != module.out_features
                        || linear.in_features != module.in_features
                    {
                        return Err(adapter_error(format!(
                            "`{name}` is {}x{} in the model, the adapter expects {}x{} (is it for another base model?)",
                            linear.out_features,
                            linear.in_features,
                            module.out_features,
                            module.in_features
                        )));
                    }
                }
            }
        }
        if !unknown.is_empty() {
            return Err(adapter_error(format!(
                "{} adapted module(s) are not linear layers of this model: {}",
                unknown.len(),
                preview(&unknown)
            )));
        }

        if let ModuleSelector::Names(names) = &self.config.target_modules {
            let unmatched: Vec<&str> = names
                .iter()
                .filter(|n| !linears.iter().any(|l| matches_suffix(l.name, n)))
                .map(String::as_str)
                .collect();
            if !unmatched.is_empty() {
                return Err(adapter_error(format!(
                    "target_modules {} match no linear layer of this model",
                    preview(&unmatched)
                )));
            }
        }

        let targeted: BTreeSet<&str> = linears
            .iter()
            .map(|l| l.name)
            .filter(|name| self.config.targets(name))
            .collect();
        let missing: Vec<&str> = targeted
            .iter()
            .filter(|name| !self.modules.contains_key(**name))
            .copied()
            .collect();
        if !missing.is_empty() {
            return Err(adapter_error(format!(
                "{ADAPTER_CONFIG_FILE} targets {} layer(s) without weights in {ADAPTER_WEIGHTS_FILE} (is it for another base model?): {}",
                missing.len(),
                preview(&missing)
            )));
        }
        let untargeted: Vec<&str> = self
            .modules
            .keys()
            .map(String::as_str)
            .filter(|name| !targeted.contains(name))
            .collect();
        if !untargeted.is_empty() {
            return Err(adapter_error(format!(
                "{ADAPTER_WEIGHTS_FILE} has weights for {} layer(s) that target_modules {} does not select: {}",
                untargeted.len(),
                self.config.target_modules,
                preview(&untargeted)
            )));
        }
        Ok(self.modules.keys().cloned().collect())
    }
}

/// Up to five names, then a count.
fn preview(names: &[&str]) -> String {
    let shown: Vec<String> = names.iter().take(5).map(|n| format!("`{n}`")).collect();
    let more = names.len().saturating_sub(5);
    if more > 0 {
        format!("{} and {more} more", shown.join(", "))
    } else {
        shown.join(", ")
    }
}

/// `base_model.model.<module>.lora_A.weight` → `(module, 0)`, `lora_B` →
/// `(module, 1)`. Also accepts the adapter name PEFT keeps in memory
/// (`lora_A.default.weight`).
fn split_key(name: &str) -> Option<(&str, usize)> {
    let rest = name.strip_prefix(KEY_PREFIX)?;
    let rest = rest.strip_suffix(".weight")?;
    for (marker, slot) in [(".lora_A", 0), (".lora_B", 1)] {
        if let Some(at) = rest.rfind(marker) {
            let tail = &rest[at + marker.len()..];
            if tail.is_empty() || (tail.starts_with('.') && !tail[1..].contains('.')) {
                let module = &rest[..at];
                return (!module.is_empty()).then_some((module, slot));
            }
        }
    }
    None
}

/// Merges an adapter into weight matrices as they are loaded: a
/// [`TensorTransform`] claiming `<module>.weight` for every adapted module.
pub struct LoraMerge<'a> {
    adapter: &'a LoraAdapter,
    scale: f32,
    merged: RefCell<BTreeSet<String>>,
}

impl<'a> LoraMerge<'a> {
    /// Merges every module of `adapter`, its delta multiplied by `scale`
    /// (`1.0` applies the adapter as trained).
    pub fn new(adapter: &'a LoraAdapter, scale: f32) -> Self {
        Self {
            adapter,
            scale,
            merged: RefCell::new(BTreeSet::new()),
        }
    }

    /// The modules merged so far.
    pub fn merged(&self) -> Vec<String> {
        self.merged.borrow().iter().cloned().collect()
    }

    /// The adapter.
    pub fn adapter(&self) -> &'a LoraAdapter {
        self.adapter
    }

    /// The user scale.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    fn module_of<'n>(&self, name: &'n str) -> Option<&'n str> {
        let module = name.strip_suffix(".weight")?;
        self.adapter.modules.contains_key(module).then_some(module)
    }
}

impl TensorTransform for LoraMerge<'_> {
    fn applies_to(&self, name: &str) -> bool {
        self.module_of(name).is_some()
    }

    fn apply(&self, name: &str, rows: usize, cols: usize, values: &mut [f32]) -> Result<()> {
        let module_name = self
            .module_of(name)
            .ok_or_else(|| adapter_error(format!("`{name}` is not adapted")))?;
        let module = &self.adapter.modules[module_name];
        if rows != module.out_features || cols != module.in_features {
            return Err(adapter_error(format!(
                "`{module_name}` is {rows}x{cols} in the model, the adapter expects {}x{} (is it for another base model?)",
                module.out_features, module.in_features
            )));
        }
        module.merge_into(values, self.scale);
        self.merged.borrow_mut().insert(module_name.to_owned());
        Ok(())
    }

    fn finish(&self) -> Result<()> {
        let merged = self.merged.borrow();
        let missing: Vec<&str> = self
            .adapter
            .modules
            .keys()
            .map(String::as_str)
            .filter(|m| !merged.contains(*m))
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(adapter_error(format!(
                "{} adapted module(s) were not found in the model: {}",
                missing.len(),
                preview(&missing)
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::tests::safetensors_file;
    use crate::source::FilesSource;
    use pollster::block_on;

    fn config(json: &str) -> LoraConfig {
        LoraConfig::from_slice(json.as_bytes()).unwrap()
    }

    #[test]
    fn parses_peft_configs() {
        let c = config(
            r#"{"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"],
                "fan_in_fan_out": false, "use_rslora": false, "bias": "none",
                "base_model_name_or_path": "HuggingFaceTB/SmolLM2-135M-Instruct",
                "rank_pattern": {}, "alpha_pattern": {}, "modules_to_save": null, "use_dora": false}"#,
        );
        assert_eq!((c.r, c.lora_alpha), (16, 32.0));
        assert_eq!(
            c.base_model.as_deref(),
            Some("HuggingFaceTB/SmolLM2-135M-Instruct")
        );
        assert!(c.targets("model.layers.0.self_attn.q_proj"));
        assert!(c.targets("model.layers.12.self_attn.v_proj"));
        assert!(!c.targets("model.layers.0.self_attn.k_proj"));
        // Suffix matches stop at module boundaries.
        assert!(!c.targets("model.layers.0.self_attn.xq_proj"));
        assert_eq!(c.scaling_for("model.layers.0.self_attn.q_proj"), 2.0);

        let rs = config(
            r#"{"r": 16, "lora_alpha": 8, "target_modules": ["q_proj"], "use_rslora": true}"#,
        );
        assert_eq!(rs.scaling_for("model.layers.0.self_attn.q_proj"), 2.0);
    }

    #[test]
    fn layers_to_transform_and_patterns() {
        let c = config(
            r#"{"r": 8, "lora_alpha": 16, "target_modules": ["gate_proj", "down_proj"],
                "layers_to_transform": [4, 5, 6, 7], "layers_pattern": null,
                "rank_pattern": {"down_proj": 4, "layers\\.5\\.mlp\\.gate_proj": 2},
                "alpha_pattern": {"down_proj": 4}}"#,
        );
        assert!(c.targets("model.layers.4.mlp.gate_proj"));
        assert!(c.targets("model.layers.7.mlp.down_proj"));
        assert!(!c.targets("model.layers.3.mlp.gate_proj"));
        assert!(!c.targets("model.layers.40.mlp.gate_proj"));
        assert_eq!(c.rank_for("model.layers.4.mlp.down_proj"), 4);
        assert_eq!(c.rank_for("model.layers.5.mlp.gate_proj"), 2);
        assert_eq!(c.rank_for("model.layers.6.mlp.gate_proj"), 8);
        assert_eq!(c.scaling_for("model.layers.4.mlp.down_proj"), 1.0);
        assert_eq!(c.scaling_for("model.layers.4.mlp.gate_proj"), 2.0);

        let single = config(
            r#"{"target_modules": ["w1"], "layers_to_transform": 2, "layers_pattern": "layers"}"#,
        );
        assert!(single.targets("model.layers.2.feed_forward.w1"));
        assert!(!single.targets("model.layers.3.feed_forward.w1"));

        // A regex ignores layers_to_transform, as in PEFT.
        let regex = config(
            r#"{"target_modules": ".*\\.(2[0-9])\\.self_attn\\.(q|v)_proj", "layers_to_transform": [1]}"#,
        );
        assert!(regex.targets("model.layers.21.self_attn.q_proj"));
        assert!(!regex.targets("model.layers.1.self_attn.q_proj"));
        assert!(!regex.targets("model.layers.21.self_attn.k_proj"));

        let all = config(r#"{"target_modules": "all-linear", "exclude_modules": ["o_proj"]}"#);
        assert!(all.targets("model.layers.0.mlp.up_proj"));
        assert!(!all.targets("model.layers.0.self_attn.o_proj"));
        assert!(!all.targets("lm_head"));
    }

    #[test]
    fn pattern_order_follows_the_file() {
        let c = config(
            r#"{"target_modules": ["q_proj"], "rank_pattern": {"q_proj": 4, "layers\\.0\\.self_attn\\.q_proj": 2}}"#,
        );
        assert_eq!(c.rank_pattern[0].0, "q_proj");
        assert_eq!(c.rank_for("model.layers.0.self_attn.q_proj"), 4);
    }

    #[test]
    fn rejects_unsupported_adapters() {
        for json in [
            r#"{"peft_type": "IA3", "target_modules": ["q_proj"]}"#,
            r#"{"use_dora": true, "target_modules": ["q_proj"]}"#,
            r#"{"lora_bias": true, "target_modules": ["q_proj"]}"#,
            r#"{"bias": "all", "target_modules": ["q_proj"]}"#,
            r#"{"modules_to_save": ["lm_head"], "target_modules": ["q_proj"]}"#,
        ] {
            assert!(
                matches!(
                    LoraConfig::from_slice(json.as_bytes()),
                    Err(Error::Unsupported(_))
                ),
                "{json}"
            );
        }
        assert!(LoraConfig::from_slice(br#"{"r": 8}"#).is_err());
        assert!(LoraConfig::from_slice(br#"{"r": 0, "target_modules": ["q"]}"#).is_err());
        assert!(LoraConfig::from_slice(br#"{"target_modules": "(unclosed"}"#).is_err());
    }

    #[test]
    fn splits_tensor_keys() {
        assert_eq!(
            split_key("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"),
            Some(("model.layers.0.self_attn.q_proj", 0))
        );
        assert_eq!(
            split_key("base_model.model.model.layers.0.mlp.down_proj.lora_B.default.weight"),
            Some(("model.layers.0.mlp.down_proj", 1))
        );
        assert_eq!(
            split_key("base_model.model.model.embed_tokens.lora_embedding_A"),
            None
        );
        assert_eq!(
            split_key("base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector"),
            None
        );
        assert_eq!(split_key("base_model.model.lm_head.weight"), None);
    }

    /// An adapter for one 3x4 layer, rank 2.
    fn tiny_adapter(config_json: &str) -> FilesSource {
        let mut source = FilesSource::new();
        source.insert(ADAPTER_CONFIG_FILE, config_json.as_bytes().to_vec());
        source.insert(
            ADAPTER_WEIGHTS_FILE,
            safetensors_file(&[
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    &[2, 4],
                    &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    &[3, 2],
                    &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                ),
            ]),
        );
        source
    }

    #[test]
    fn loads_and_merges() {
        let source = tiny_adapter(r#"{"r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}"#);
        let adapter = block_on(LoraAdapter::load(&source)).unwrap();
        let module = adapter.module("model.layers.0.self_attn.q_proj").unwrap();
        assert_eq!(
            (module.rank, module.out_features, module.in_features),
            (2, 3, 4)
        );
        assert_eq!(module.scaling, 2.0);

        let linears = [
            LinearInfo {
                name: "model.layers.0.self_attn.q_proj",
                out_features: 3,
                in_features: 4,
            },
            LinearInfo {
                name: "model.layers.0.self_attn.k_proj",
                out_features: 3,
                in_features: 4,
            },
        ];
        assert_eq!(
            adapter.plan(&linears).unwrap(),
            ["model.layers.0.self_attn.q_proj"]
        );

        // W = 0: W' = 2 · 0.5 · B·A.
        let merge = LoraMerge::new(&adapter, 0.5);
        assert!(merge.applies_to("model.layers.0.self_attn.q_proj.weight"));
        assert!(!merge.applies_to("model.layers.0.self_attn.k_proj.weight"));
        assert!(merge.finish().is_err());
        let mut w = vec![0f32; 12];
        merge
            .apply("model.layers.0.self_attn.q_proj.weight", 3, 4, &mut w)
            .unwrap();
        assert_eq!(
            w,
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );
        assert!(merge.finish().is_ok());
        let mut wrong = vec![0f32; 8];
        assert!(
            merge
                .apply("model.layers.0.self_attn.q_proj.weight", 2, 4, &mut wrong)
                .is_err()
        );
    }

    #[test]
    fn plan_fails_loudly() {
        let linear = |name, out, inp| LinearInfo {
            name,
            out_features: out,
            in_features: inp,
        };
        let load = |json: &str| block_on(LoraAdapter::load(&tiny_adapter(json))).unwrap();
        let adapter = load(r#"{"r": 2, "target_modules": ["q_proj"]}"#);
        // The adapted layer is missing.
        let err = adapter
            .plan(&[linear("model.layers.0.self_attn.k_proj", 3, 4)])
            .unwrap_err();
        assert!(err.to_string().contains("not linear layers"), "{err}");
        // Wrong shape.
        let err = adapter
            .plan(&[linear("model.layers.0.self_attn.q_proj", 4, 4)])
            .unwrap_err();
        assert!(err.to_string().contains("another base model"), "{err}");
        // The config targets a layer without weights.
        let err = adapter
            .plan(&[
                linear("model.layers.0.self_attn.q_proj", 3, 4),
                linear("model.layers.1.self_attn.q_proj", 3, 4),
            ])
            .unwrap_err();
        assert!(err.to_string().contains("without weights"), "{err}");
        // A target name matching nothing.
        let adapter = load(r#"{"r": 2, "target_modules": ["q_proj", "w9"]}"#);
        let err = adapter
            .plan(&[linear("model.layers.0.self_attn.q_proj", 3, 4)])
            .unwrap_err();
        assert!(err.to_string().contains("`w9`"), "{err}");
        // Weights the config does not target.
        let adapter = load(r#"{"r": 2, "target_modules": ["q_proj"], "layers_to_transform": [3]}"#);
        let err = adapter
            .plan(&[linear("model.layers.0.self_attn.q_proj", 3, 4)])
            .unwrap_err();
        assert!(err.to_string().contains("does not select"), "{err}");
        // Rank disagreeing with the config.
        let err = block_on(LoraAdapter::load(&tiny_adapter(
            r#"{"r": 4, "target_modules": ["q_proj"]}"#,
        )))
        .unwrap_err();
        assert!(err.to_string().contains("rank"), "{err}");
        // Not an adapter.
        assert!(block_on(LoraAdapter::load(&FilesSource::new())).is_err());
    }
}
