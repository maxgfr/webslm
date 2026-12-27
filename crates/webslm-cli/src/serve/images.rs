//! `POST /v1/images/generations`: text-to-image models, in the OpenAI
//! format with `b64_json` responses.
//!
//! Each image model lives on its own thread (GPU devices are not `Send`)
//! and takes requests in order, one at a time. A client that disconnects
//! cancels its request before the next denoising step.
//!
//! Besides OpenAI's fields (`model`, `prompt`, `n`, `size`,
//! `response_format`, `output_format`), requests may set `seed`, `steps`,
//! `guidance_scale` and `negative_prompt`. `response_format: "url"` is
//! refused with a 400: images are returned inline only.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use webslm_models::{GeneratedImage, ImageOptions};
use webslm_native::image::{ImageLoadRequest, load_image, random_seed};

use super::{
    ApiError, AppState, MAX_JSON_BYTES, ModelSpec, RequestBody, ServerOptions, parse_json, unix_now,
};
use crate::CliResult;
use crate::args::Quant;

/// Most images one request may ask for.
pub const MAX_IMAGES: usize = 4;

/// One request to an image model.
struct ImageJob {
    prompt: String,
    options: ImageOptions,
    n: usize,
    reply: oneshot::Sender<Result<Vec<GeneratedImage>, ApiError>>,
}

/// The handle HTTP handlers use to reach an image model thread.
pub(super) struct ImageHandle {
    pub(super) id: String,
    pub(super) created: u64,
    pub(super) device: String,
    /// Width and height must be multiples of it.
    size_multiple: usize,
    /// The pipeline's default size, steps and guidance.
    defaults: ImageOptions,
    jobs: mpsc::UnboundedSender<ImageJob>,
}

/// Loads the pipeline of `spec` on a new thread and serves its requests
/// there. Returns once it is loaded.
pub(super) fn spawn_image_model(
    spec: ModelSpec,
    options: &ServerOptions,
) -> CliResult<ImageHandle> {
    let request = ImageLoadRequest {
        dir: spec.dir.clone(),
        decoder: None,
        format: match options.weight_format {
            Quant::Format(format) => Some(format),
            Quant::Auto => None,
        },
        text_format: None,
        device: options.device,
    };
    let (ready_tx, ready_rx) =
        std::sync::mpsc::channel::<Result<(String, usize, ImageOptions), String>>();
    let (jobs_tx, mut jobs_rx) = mpsc::unbounded_channel::<ImageJob>();
    let id = spec.id.clone();
    std::thread::Builder::new()
        .name(format!("image model {}", spec.id))
        .spawn(move || {
            let loaded = match load_image(&request) {
                Ok(loaded) => loaded,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            if let Some(note) = &loaded.note {
                eprintln!("{id}: {note}");
            }
            let info = loaded.engine.info();
            let ready = (
                loaded.device.clone(),
                info.size_multiple,
                info.default_options(),
            );
            let _ = ready_tx.send(Ok(ready));
            while let Some(job) = jobs_rx.blocking_recv() {
                let mut images = Vec::with_capacity(job.n);
                let mut result = Ok(());
                for i in 0..job.n {
                    let options = ImageOptions {
                        seed: job.options.seed.wrapping_add(i as u64),
                        ..job.options.clone()
                    };
                    // A closed reply channel means the client went away.
                    let image = loaded
                        .engine
                        .generate(&job.prompt, &options, &mut |_| !job.reply.is_closed());
                    match image {
                        Ok(image) => images.push(image),
                        Err(e) => {
                            result = Err(e);
                            break;
                        }
                    }
                }
                let _ = job.reply.send(result.map(|()| images).map_err(|e| match e {
                    webslm_models::ModelError::State(message) => {
                        ApiError::bad_request(message, None)
                    }
                    other => ApiError::internal(other),
                }));
            }
        })?;
    let (device, size_multiple, defaults) = ready_rx
        .recv()
        .map_err(|_| format!("the thread loading {} stopped", spec.id))?
        .map_err(|e| format!("cannot load {}: {e}", spec.id))?;
    Ok(ImageHandle {
        id: spec.id,
        created: unix_now(),
        device,
        size_multiple,
        defaults,
        jobs: jobs_tx,
    })
}

/// The body of `/v1/images/generations` (unknown OpenAI fields such as
/// `quality` or `user` are ignored).
#[derive(Debug, Deserialize)]
pub(super) struct ImageRequest {
    model: Option<String>,
    prompt: Option<String>,
    n: Option<usize>,
    size: Option<String>,
    response_format: Option<String>,
    output_format: Option<String>,
    seed: Option<u64>,
    steps: Option<usize>,
    guidance_scale: Option<f32>,
    negative_prompt: Option<String>,
}

/// `"WIDTHxHEIGHT"`; `None` or `"auto"` is `default`.
fn parse_size(size: Option<&str>, default: (usize, usize)) -> Result<(usize, usize), ApiError> {
    let bad = || {
        ApiError::bad_request(
            format!(
                "`size` must be WIDTHxHEIGHT (e.g. 512x512) or auto, got `{}`",
                size.unwrap_or_default()
            ),
            Some("size"),
        )
    };
    match size {
        None | Some("auto") => Ok(default),
        Some(size) => {
            let (w, h) = size.split_once('x').ok_or_else(bad)?;
            let w = w.trim().parse::<usize>().map_err(|_| bad())?;
            let h = h.trim().parse::<usize>().map_err(|_| bad())?;
            Ok((w, h))
        }
    }
}

impl ImageRequest {
    /// The prompt, image count and options (unset ones from `defaults`,
    /// the model's); refuses `url` responses and output formats other than
    /// PNG.
    fn parse(self, defaults: &ImageOptions) -> Result<(String, usize, ImageOptions), ApiError> {
        let prompt = self
            .prompt
            .ok_or_else(|| ApiError::bad_request("`prompt` is required", Some("prompt")))?;
        match self.response_format.as_deref() {
            None | Some("b64_json") => {}
            Some("url") => {
                return Err(ApiError::bad_request(
                    "`response_format: \"url\"` is not supported: this server does not host files; ask for `b64_json` (the image is returned inline, base64-encoded PNG)",
                    Some("response_format"),
                ));
            }
            Some(other) => {
                return Err(ApiError::bad_request(
                    format!("`response_format` must be `b64_json`, got `{other}`"),
                    Some("response_format"),
                ));
            }
        }
        match self.output_format.as_deref() {
            None | Some("png") => {}
            Some(other) => {
                return Err(ApiError::bad_request(
                    format!("`output_format` `{other}` is not supported: images are PNG"),
                    Some("output_format"),
                ));
            }
        }
        let n = self.n.unwrap_or(1);
        if n == 0 || n > MAX_IMAGES {
            return Err(ApiError::bad_request(
                format!("`n` must be between 1 and {MAX_IMAGES}, got {n}"),
                Some("n"),
            ));
        }
        let (width, height) = parse_size(self.size.as_deref(), (defaults.width, defaults.height))?;
        let options = ImageOptions {
            width,
            height,
            steps: self.steps.unwrap_or(defaults.steps),
            guidance: self.guidance_scale.unwrap_or(defaults.guidance),
            seed: self.seed.unwrap_or_else(random_seed),
            negative_prompt: self.negative_prompt.unwrap_or_default(),
        };
        options
            .validate()
            .map_err(|e| ApiError::bad_request(e.to_string(), None))?;
        Ok((prompt, n, options))
    }
}

impl AppState {
    /// The image model a request names (like [`AppState::find`] for text
    /// models); the only one when none is given.
    fn find_image(&self, requested: Option<&str>) -> Result<&ImageHandle, ApiError> {
        let Some(name) = requested.filter(|n| !n.is_empty()) else {
            return match self.images.as_slice() {
                [only] => Ok(only),
                [] => Err(ApiError::bad_request(
                    "this server has no text-to-image model (serve a diffusers pipeline such as IDKiro/sdxs-512-dreamshaper)",
                    Some("model"),
                )),
                _ => Err(ApiError::bad_request(
                    "`model` is required when several image models are served",
                    Some("model"),
                )),
            };
        };
        let short = |id: &str| id.rsplit('/').next().unwrap_or(id).to_ascii_lowercase();
        let found = self
            .images
            .iter()
            .find(|m| m.id == name)
            .or_else(|| self.images.iter().find(|m| m.id.eq_ignore_ascii_case(name)))
            .or_else(|| self.images.iter().find(|m| short(&m.id) == short(name)));
        match found {
            Some(model) => Ok(model),
            None if self.find(Some(name)).is_ok() => Err(ApiError::bad_request(
                format!(
                    "`{name}` is a text model; /v1/images/generations needs a text-to-image model"
                ),
                Some("model"),
            )),
            None => {
                let ids: Vec<String> = self.images.iter().map(|m| m.id.clone()).collect();
                Err(ApiError::model_not_found(name, &ids))
            }
        }
    }
}

/// The `/v1/models` entries of the image models.
pub(super) fn list_entries(images: &[ImageHandle]) -> Vec<Value> {
    images
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": m.created,
                "owned_by": "webslm",
                "type": "image",
                "device": m.device,
                "size_multiple": m.size_multiple,
            })
        })
        .collect()
}

/// `POST /v1/images/generations`.
pub(super) async fn generations(
    State(state): State<Arc<AppState>>,
    body: RequestBody<MAX_JSON_BYTES>,
) -> Response {
    let result = async {
        let request: ImageRequest = parse_json(&body.bytes)?;
        let handle = state.find_image(request.model.as_deref())?;
        let (prompt, n, options) = request.parse(&handle.defaults)?;
        let m = handle.size_multiple;
        if !options.width.is_multiple_of(m) || !options.height.is_multiple_of(m) {
            return Err(ApiError::bad_request(
                format!(
                    "`size` {}x{}: width and height must be multiples of {m} for {}",
                    options.width, options.height, handle.id
                ),
                Some("size"),
            ));
        }
        let size = format!("{}x{}", options.width, options.height);
        let (tx, rx) = oneshot::channel();
        handle
            .jobs
            .send(ImageJob {
                prompt,
                options,
                n,
                reply: tx,
            })
            .map_err(|_| ApiError::internal("the model thread stopped"))?;
        let images = rx
            .await
            .map_err(|_| ApiError::internal("the model thread stopped"))??;
        let mut data = Vec::with_capacity(images.len());
        for image in &images {
            let png = image.to_png().map_err(ApiError::internal)?;
            data.push(json!({
                "b64_json": base64::engine::general_purpose::STANDARD.encode(png),
                "seed": image.seed,
            }));
        }
        Ok::<_, ApiError>(Json(json!({
            "created": unix_now(),
            "data": data,
            "output_format": "png",
            "size": size,
        })))
    }
    .await;
    match result {
        Ok(json) => json.into_response(),
        Err(e) => e.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(value: Value) -> Result<(String, usize, ImageOptions), ApiError> {
        serde_json::from_value::<ImageRequest>(value)
            .unwrap()
            .parse(&ImageOptions::default())
    }

    #[test]
    fn parses_image_requests() {
        let (prompt, n, options) = request(json!({
            "model": "m", "prompt": "a fox", "n": 2, "size": "768x512",
            "response_format": "b64_json", "seed": 7, "steps": 2,
            "guidance_scale": 1.5, "negative_prompt": "blur", "quality": "hd", "user": "u"
        }))
        .unwrap();
        assert_eq!((prompt.as_str(), n), ("a fox", 2));
        assert_eq!((options.width, options.height), (768, 512));
        assert_eq!((options.seed, options.steps, options.guidance), (7, 2, 1.5));
        let (_, n, options) = request(json!({"prompt": "x", "size": "auto"})).unwrap();
        assert_eq!(
            (n, options.width, options.height, options.steps),
            (1, 512, 512, 1)
        );
        let sana = ImageOptions {
            width: 1024,
            height: 1024,
            steps: 2,
            guidance: 4.5,
            ..ImageOptions::default()
        };
        let parsed = serde_json::from_value::<ImageRequest>(json!({"prompt": "x", "steps": 1}))
            .unwrap()
            .parse(&sana)
            .unwrap();
        assert_eq!(
            (parsed.2.width, parsed.2.steps, parsed.2.guidance),
            (1024, 1, 4.5)
        );
    }

    #[test]
    fn refuses_urls_and_bad_fields() {
        let url = request(json!({"prompt": "x", "response_format": "url"})).unwrap_err();
        assert_eq!(url.status, axum::http::StatusCode::BAD_REQUEST);
        assert!(url.message.contains("b64_json"), "{}", url.message);
        assert_eq!(url.param.as_deref(), Some("response_format"));
        for bad in [
            json!({}),
            json!({"prompt": "x", "n": 0}),
            json!({"prompt": "x", "n": 9}),
            json!({"prompt": "x", "size": "big"}),
            json!({"prompt": "x", "size": "0x512"}),
            json!({"prompt": "x", "output_format": "jpeg"}),
            json!({"prompt": "x", "steps": 0}),
        ] {
            let e = request(bad.clone()).unwrap_err();
            assert_eq!(e.status, axum::http::StatusCode::BAD_REQUEST, "{bad}");
        }
    }
}
