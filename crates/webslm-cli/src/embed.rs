//! `webslm embed`: embeddings of texts with an encoder (BERT, ModernBERT,
//! model2vec), printed as JSON.

use std::io::BufRead;

use serde_json::json;
use webslm_models::{EmbedOptions, supported_encoder_types};
use webslm_native::{LoadRequest, load_encoder, with_encoder};

use crate::CliResult;
use crate::args::EmbedArgs;
use crate::model::locate;

/// The texts to embed: the arguments, else the lines of stdin.
fn texts(args: &EmbedArgs) -> CliResult<Vec<String>> {
    if !args.texts.is_empty() {
        return Ok(args.texts.clone());
    }
    let mut lines = Vec::new();
    for line in std::io::stdin().lock().lines() {
        lines.push(line?);
    }
    if lines.is_empty() {
        return Err("no text to embed: pass texts as arguments or one per line on stdin".into());
    }
    Ok(lines)
}

/// Loads the encoder, embeds the texts and prints `{ model, dimensions,
/// pooling, normalize, data: [{ index, tokens, embedding }] }`.
pub fn run(args: EmbedArgs) -> CliResult {
    let located = locate(&args.repo)?;
    if !webslm_native::is_encoder(&located.dir) {
        return Err(format!(
            "{} is not an embedding model webslm runs (model_type {})",
            located.id,
            supported_encoder_types().join(", ")
        )
        .into());
    }
    let texts = texts(&args)?;
    let request = LoadRequest {
        dir: located.dir.clone(),
        format: args.quant,
        activations: webslm_models::Activations::Quantized,
        context_length: None,
        // Encoders have no KV cache.
        kv_cache: webslm_models::KvCacheOptions::default(),
        kv_eviction: None,
        adapter: None,
        device: args.device,
        quantized_dir: None,
        deterministic: false,
        vision: false,
        mtp: false,
    };
    let loaded = load_encoder(&request)?;
    eprintln!(
        "loaded {} on {} ({})",
        located.id,
        loaded.device,
        loaded.format.as_str()
    );
    if let Some(note) = &loaded.note {
        eprintln!("{note}");
    }
    let options = EmbedOptions {
        pooling: args.pooling,
        normalize: args.normalize,
    };
    let (embeddings, pooling, normalize) = with_encoder!(&loaded.engine, encoder => {
        let embeddings = pollster::block_on(encoder.embed(&texts, &options))?;
        let pooling: Vec<&str> = match args.pooling {
            Some(p) => vec![p.as_str()],
            None => encoder.sentence.pooling.iter().map(|p| p.as_str()).collect(),
        };
        (embeddings, pooling, args.normalize.unwrap_or(encoder.normalizes()))
    });
    let data: Vec<_> = embeddings
        .vectors()
        .zip(&embeddings.tokens)
        .enumerate()
        .map(|(index, (vector, tokens))| {
            json!({"index": index, "tokens": tokens, "embedding": vector})
        })
        .collect();
    let out = json!({
        "model": located.id,
        "dimensions": embeddings.dimensions,
        "pooling": pooling,
        "normalize": normalize,
        "data": data,
    });
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
