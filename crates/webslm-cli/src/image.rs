//! `webslm image`: text-to-image generation with a diffusers pipeline,
//! written as a PNG file.

use std::time::Instant;

use indicatif::{ProgressBar, ProgressStyle};
use webslm_models::{ImageOptions, ImageProgress};
use webslm_native::image::{ImageLoadRequest, LoadedImage, is_image_pipeline, load_image};

use crate::CliResult;
use crate::args::ImageArgs;
use crate::model::locate;

pub use webslm_native::image::random_seed;

/// Loads the pipeline (and decoder) a command line names, pulling them on
/// first use.
pub fn load(
    repo: &str,
    decoder: Option<&str>,
    device: crate::model::Device,
    format: webslm_core::WeightFormat,
    text_format: Option<webslm_core::WeightFormat>,
) -> CliResult<(String, LoadedImage)> {
    let located = locate(repo)?;
    let dir = match &located.snapshot {
        Some(snapshot) => snapshot.dir.clone(),
        None => located.dir.clone(),
    };
    if !is_image_pipeline(&dir) {
        return Err(format!(
            "{} is not a text-to-image pipeline (no model_index.json): webslm image runs diffusers pipelines such as IDKiro/sdxs-512-dreamshaper",
            located.id
        )
        .into());
    }
    let decoder = match decoder {
        Some(arg) => {
            let found = locate(arg)?;
            Some(match &found.snapshot {
                Some(snapshot) => snapshot.dir.clone(),
                None => found.dir,
            })
        }
        None => None,
    };
    let loaded = load_image(&ImageLoadRequest {
        dir,
        decoder,
        format: Some(format),
        text_format,
        device,
    })?;
    Ok((located.id, loaded))
}

/// `webslm image`.
pub fn run(args: ImageArgs) -> CliResult {
    let start = Instant::now();
    let (id, loaded) = load(
        &args.repo,
        args.decoder.as_deref(),
        args.device,
        args.quant,
        args.text_quant,
    )?;
    if let Some(note) = &loaded.note {
        eprintln!("{note}");
    }
    let info = loaded.engine.info();
    eprintln!(
        "{id}: {} with the {} decoder and {}, {} on {} (loaded in {:.1} s)",
        info.pipeline,
        info.decoder,
        info.scheduler,
        loaded.format,
        loaded.device,
        start.elapsed().as_secs_f64()
    );
    let seed = args.seed.unwrap_or_else(random_seed);
    let defaults = info.default_options();
    let (width, height) = args.size.unwrap_or((defaults.width, defaults.height));
    let options = ImageOptions {
        width,
        height,
        steps: args.steps.unwrap_or(defaults.steps),
        guidance: args.guidance.unwrap_or(defaults.guidance),
        seed,
        negative_prompt: args.negative_prompt.clone(),
    };
    options.validate()?;
    let steps = options.steps;
    let bar = ProgressBar::new(steps as u64);
    bar.set_style(
        ProgressStyle::with_template("{msg:10} [{bar:30}] {pos}/{len} steps")
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("=> "),
    );
    let start = Instant::now();
    let image = loaded
        .engine
        .generate(&args.prompt, &options, &mut |progress| {
            match progress {
                ImageProgress::Encoding => bar.set_message("encoding"),
                ImageProgress::Denoising { step, .. } => {
                    bar.set_message("denoising");
                    bar.set_position(step as u64);
                }
                ImageProgress::Decoding => {
                    bar.set_position(steps as u64);
                    bar.set_message("decoding");
                }
            }
            true
        });
    bar.finish_and_clear();
    let image = image?;
    let elapsed = start.elapsed().as_secs_f64();
    let png = image.to_png()?;
    std::fs::write(&args.output, png)
        .map_err(|e| format!("cannot write {}: {e}", args.output.display()))?;
    eprintln!(
        "wrote {} ({}x{}, seed {seed}, {} step{}) in {elapsed:.2} s",
        args.output.display(),
        image.width,
        image.height,
        steps,
        if steps == 1 { "" } else { "s" }
    );
    Ok(())
}
