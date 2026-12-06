//! Metadata-defined decision head over the encoder's final states.
//! Layout follows the ModernBERT decision graph in llama.cpp
//! (src/models/modern-bert.cpp, MIT); see THIRD_PARTY.md.

use serde::Deserialize;
use serde_json::{Value, json};
use webslm_core::chat::{ChatTemplate, RenderOptions};
use webslm_core::tokenizer::SpecialTokens;
use webslm_core::{ModelConfig, Tokenizer, WeightFormat, WeightSource};
use webslm_ops::{Backend, EncoderAttentionParams, Gelu, Unary};

use crate::blocks::{LayerNorm, Linear, Loader};
use crate::decision::{
    DecisionInfo, DecisionRequest, DecisionResult, QuestionType, Temperatures, invalid, readout,
    validate_temperatures,
};
use crate::error::{ModelError, Result, backend};

use super::{config_usize, segment_attention};

#[derive(Deserialize)]
struct Config {
    block_count: usize,
    max_head_tokens: usize,
    #[serde(default)]
    temperatures: Temperatures,
    num_attention_heads: Option<usize>,
}

struct Block<B: Backend> {
    norm1: LayerNorm<B>,
    qkv: Linear<B>,
    out: Linear<B>,
    norm2: LayerNorm<B>,
    up: Linear<B>,
    down: Linear<B>,
}

pub(super) struct DecisionHead<B: Backend> {
    info: DecisionInfo,
    types: B::Weight,
    blocks: Vec<Block<B>>,
    scorer_norm: LayerNorm<B>,
    scorer: Linear<B>,
    output: Linear<B>,
    params: EncoderAttentionParams,
    max_head_tokens: usize,
    template: ChatTemplate,
    mask: u32,
    sep: u32,
    mask_text: String,
}

pub(super) struct Prepared {
    pub ids: Vec<u32>,
    markers: Vec<usize>,
    kind: QuestionType,
}

fn template_source(config: &Value) -> Option<&str> {
    config
        .get("systemone_template")
        .and_then(Value::as_str)
        .or_else(|| {
            config
                .get("chat_template")
                .and_then(Value::as_array)?
                .iter()
                .find(|entry| entry.get("name").and_then(Value::as_str) == Some("systemone"))?
                .get("template")?
                .as_str()
        })
}

impl<B: Backend> DecisionHead<B> {
    pub(super) async fn load<S: WeightSource>(
        config: &ModelConfig,
        loader: &Loader<'_, S, B>,
        tokenizer: &Tokenizer,
        tokenizer_config: Option<&Value>,
        hidden: usize,
    ) -> Result<Option<Self>> {
        let Some(value) = config.get("decision") else {
            return Ok(None);
        };
        let metadata: Config = serde_json::from_value(value.clone())
            .map_err(|e| ModelError::Weights(format!("invalid decision metadata: {e}")))?;
        validate_temperatures(&metadata.temperatures)?;
        let heads = match metadata.num_attention_heads {
            Some(heads) => heads,
            None => config_usize(config, "num_attention_heads")?,
        };
        if heads == 0
            || hidden == 0
            || !hidden.is_multiple_of(heads)
            || metadata.block_count == 0
            || metadata.max_head_tokens < 4
        {
            return Err(ModelError::Weights(
                "invalid decision head dimensions or limits".into(),
            ));
        }
        // Bound work by the actual checkpoint, not an untrusted block count.
        if metadata.block_count > loader.checkpoint.tensor_names().count() {
            return Err(ModelError::Weights(
                "decision block count exceeds tensor count".into(),
            ));
        }
        let tokenizer_config = tokenizer_config
            .ok_or_else(|| ModelError::Weights("no decision tokenizer config".into()))?;
        let gguf = config.get("gguf_metadata");
        let template = ChatTemplate::new(
            template_source(tokenizer_config)
                .or_else(|| gguf?.get("tokenizer.chat_template.systemone")?.as_str())
                .ok_or_else(|| ModelError::Weights("no systemone template".into()))?,
            SpecialTokens::from_tokenizer_config(tokenizer_config),
        )?;
        let token = |name: &str, metadata_key: &str| -> Result<(String, u32)> {
            if let Some(id) = gguf
                .and_then(|m| m.get(metadata_key))
                .and_then(Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
            {
                let text = tokenizer
                    .id_to_token(id)
                    .ok_or_else(|| ModelError::Weights(format!("unknown {name}")))?;
                return Ok((text, id));
            }
            let text = tokenizer_config
                .get(name)
                .and_then(|v| v.as_str().or_else(|| v.get("content")?.as_str()))
                .ok_or_else(|| ModelError::Weights(format!("no {name} in decision tokenizer")))?;
            let id = tokenizer
                .token_to_id(text)
                .ok_or_else(|| ModelError::Weights(format!("unknown {name}")))?;
            Ok((text.to_owned(), id))
        };
        let (mask_text, mask) = token("mask_token", "tokenizer.ggml.mask_token_id")?;
        let (_, sep) = token("sep_token", "tokenizer.ggml.seperator_token_id")?;
        if mask == sep {
            return Err(ModelError::Weights("decision markers must differ".into()));
        }
        let eps = config
            .get("norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5);
        if !(eps.is_finite() && eps > 0.0) {
            return Err(ModelError::Weights(
                "invalid decision layer norm epsilon".into(),
            ));
        }
        let types = loader
            .with_format(WeightFormat::F32)
            .weight("type_emb.weight")
            .await?;
        if loader.backend.weight_shape(&types) != [3, hidden] {
            return Err(ModelError::Weights(
                "expected three decision type embeddings".into(),
            ));
        }
        let mut blocks = Vec::new();
        for i in 0..metadata.block_count {
            let p = format!("head.layers.{i}");
            // PyTorch MultiheadAttention's in_proj_weight and in_proj_bias
            // use underscores instead of a dot. GGUF maps to dotted names.
            let qkv = if loader.has(&format!("{p}.self_attn.in_proj.weight")) {
                Linear::load(loader, &format!("{p}.self_attn.in_proj")).await?
            } else {
                let name = format!("{p}.self_attn.in_proj_weight");
                let shape = loader.shape(&name)?;
                let [out_dim, in_dim] = shape[..] else {
                    return Err(ModelError::Weights(format!("invalid {name} shape")));
                };
                Linear::from_weight(
                    loader.weight(&name).await?,
                    loader
                        .optional_vector(&format!("{p}.self_attn.in_proj_bias"))
                        .await?,
                    out_dim,
                    in_dim,
                    &name,
                    loader.stored_format(),
                )
            };
            let out = Linear::load(loader, &format!("{p}.self_attn.out_proj")).await?;
            let up = Linear::load(loader, &format!("{p}.linear1")).await?;
            let down = Linear::load(loader, &format!("{p}.linear2")).await?;
            if qkv.in_features() != hidden
                || qkv.out_features() != 3 * hidden
                || out.in_features() != hidden
                || out.out_features() != hidden
                || up.in_features() != hidden
                || down.in_features() != up.out_features()
                || down.out_features() != hidden
            {
                return Err(ModelError::Weights(format!(
                    "invalid decision block {i} shapes"
                )));
            }
            blocks.push(Block {
                norm1: LayerNorm::load(loader, &format!("{p}.norm1"), eps).await?,
                qkv,
                out,
                norm2: LayerNorm::load(loader, &format!("{p}.norm2"), eps).await?,
                up,
                down,
            });
        }
        let scorer = Linear::load(loader, "scorer.1").await?;
        let output = Linear::load(loader, "scorer.3").await?;
        if scorer.in_features() != hidden
            || output.in_features() != scorer.out_features()
            || output.out_features() != 1
        {
            return Err(ModelError::Weights(
                "incompatible decision scorer shapes".into(),
            ));
        }
        let head_dim = hidden / heads;
        Ok(Some(Self {
            info: DecisionInfo {
                kind: "head",
                types: QuestionType::ALL,
                temperatures: metadata.temperatures,
            },
            types,
            blocks,
            scorer_norm: LayerNorm::load(loader, "scorer.0", eps).await?,
            scorer,
            output,
            params: EncoderAttentionParams {
                num_heads: heads,
                head_dim,
                scale: 1.0 / (head_dim as f32).sqrt(),
                window: None,
            },
            max_head_tokens: metadata.max_head_tokens,
            template,
            mask,
            sep,
            mask_text,
        }))
    }

    pub(super) fn info(&self) -> &DecisionInfo {
        &self.info
    }

    pub(super) fn linears(&self) -> Vec<&Linear<B>> {
        self.blocks
            .iter()
            .flat_map(|b| [&b.qkv, &b.out, &b.up, &b.down])
            .chain([&self.scorer, &self.output])
            .collect()
    }

    pub(super) fn prepare(
        &self,
        tokenizer: &Tokenizer,
        request: &DecisionRequest,
        limit: Option<usize>,
    ) -> Result<Vec<Prepared>> {
        request.validate()?;
        let tokenizer = tokenizer.with_truncation(None)?;
        request.questions.iter().map(|question| {
            let choices = question.choices()?;
            let sanitize = |s: &str| s.replace(&self.mask_text, " ");
            let options = choices.iter().enumerate().map(|(i,s)| match question.kind {
                QuestionType::Score => json!({"key": i.to_string(), "description": sanitize(s)}),
                _ => json!({"key": sanitize(s), "description": null}),
            }).collect::<Vec<_>>();
            let kwargs = json!({"type":question.kind.name(), "instructions":sanitize(&question.question),
                "state":sanitize(&request.state), "options":options, "id":"", "images":[]});
            let render = RenderOptions {
                kwargs: kwargs.as_object().cloned().unwrap_or_default(),
                ..Default::default()
            };
            let text = self.template.render(&[], &render)?;
            let ids = tokenizer.encode(&text, false)?;
            let markers: Vec<_> = ids.iter().enumerate().filter_map(|(i,&id)| (id == self.mask).then_some(i)).collect();
            if markers.len() != choices.len() || markers[0] < 2 || ids[markers[0]-1] != self.sep || ids.last() != Some(&self.sep) {
                return Err(invalid("the systemone template produced an invalid option layout"));
            }
            let head_end = markers[0]-1;
            let opts_end = ids[*markers.last().ok_or_else(|| invalid("no option markers"))?..].iter()
                .position(|&v| v == self.sep).map(|p| p+markers[markers.len()-1])
                .ok_or_else(|| invalid("no options separator"))?;
            if opts_end + 1 >= ids.len() { return Err(invalid("no state segment")); }
            // Retain the option markers when capping the question/option prefix.
            let mut parts: Vec<_> = markers.iter().enumerate().map(|(i,&start)|
                &ids[start..markers.get(i+1).copied().unwrap_or(opts_end)]
            ).collect();
            let initial = parts.iter().map(|p| p.len().min(65)).sum::<usize>();
            let cap = if initial.saturating_add(16) > self.max_head_tokens {
                ((self.max_head_tokens.saturating_sub(16))/parts.len()).clamp(4,65)
            } else { 65 };
            for part in &mut parts { *part = &part[..part.len().min(cap)]; }
            let options_len: usize = parts.iter().map(|p| p.len()).sum();
            let question_len = self.max_head_tokens.saturating_sub(options_len).max(8);
            let mut tokens = ids[..head_end.min(1+question_len)].to_vec();
            tokens.push(self.sep);
            let mut markers = Vec::new();
            for part in parts { markers.push(tokens.len()); tokens.extend_from_slice(part); }
            tokens.extend_from_slice(&ids[opts_end..]);
            if limit.is_some_and(|max| tokens.len() > max) { return Err(invalid("decision prompt exceeds the encoder context")); }
            Ok(Prepared { ids: tokens, markers, kind: question.kind })
        }).collect()
    }

    /// One head pass per question type. Segment attention prevents questions
    /// from seeing each other's tokens, even though their projections batch.
    pub(super) async fn decide(
        &self,
        b: &B,
        hidden: &B::Tensor,
        prompts: &[Prepared],
    ) -> Result<Vec<DecisionResult>> {
        let offsets: Vec<_> = prompts
            .iter()
            .scan(0, |offset, p| {
                let at = *offset;
                *offset += p.ids.len();
                Some(at)
            })
            .collect();
        let mut results: Vec<Option<DecisionResult>> = (0..prompts.len()).map(|_| None).collect();
        for (kind_index, kind) in QuestionType::ALL.into_iter().enumerate() {
            let group: Vec<_> = prompts
                .iter()
                .enumerate()
                .filter(|(_, p)| p.kind == kind)
                .collect();
            if group.is_empty() {
                continue;
            }
            let segments: Vec<_> = group.iter().map(|(_, p)| p.ids.len()).collect();
            let slices = group
                .iter()
                .map(|(i, p)| {
                    b.slice_rows(hidden, offsets[*i], p.ids.len())
                        .map_err(backend)
                })
                .collect::<Result<Vec<_>>>()?;
            let mut x = b.concat_rows(&slices).map_err(backend)?;
            let type_row = b
                .embedding(&self.types, &[kind_index as u32])
                .map_err(backend)?;
            x = b.add(&x, &type_row).map_err(backend)?;
            let d = self.params.num_heads * self.params.head_dim;
            for block in &self.blocks {
                let qkv = block.qkv.forward(b, &block.norm1.forward(b, &x)?)?;
                let parts = b.split_cols(&qkv, &[d; 3]).map_err(backend)?;
                let attn =
                    segment_attention(b, &parts[0], &parts[1], &parts[2], &segments, &self.params)?;
                x = block.out.forward_residual(b, &attn, &x, None)?;
                let up = block.up.forward(b, &block.norm2.forward(b, &x)?)?;
                let act = b.unary(&up, Unary::Relu).map_err(backend)?;
                x = block.down.forward_residual(b, &act, &x, None)?;
            }
            let y = self.scorer.forward(b, &self.scorer_norm.forward(b, &x)?)?;
            let y = b.gelu(&y, Gelu::Erf).map_err(backend)?;
            let scores = b
                .read(&self.output.forward(b, &y)?)
                .await
                .map_err(backend)?;
            let mut offset = 0;
            for (i, p) in group {
                let raw = p
                    .markers
                    .iter()
                    .map(|&m| f64::from(scores[offset + m]))
                    .collect::<Vec<_>>();
                results[i] = Some(readout(kind, &raw, &self.info.temperatures)?);
                offset += p.ids.len();
            }
        }
        results
            .into_iter()
            .map(|r| r.ok_or_else(|| invalid("missing decision output")))
            .collect()
    }
}
