//! Images and videos of a `chat` call, as the JavaScript side passes them:
//! a JSON array describing each, in the order of the messages' image and
//! video parts, and one byte buffer holding their pixels (or files) back to
//! back.
//!
//! Each entry is one of
//!
//! - `{"kind": "image", "encoding": "rgba", "width": w, "height": h,
//!   "byteLength": n}`: `w * h * 4` bytes of RGBA pixels (what a canvas or
//!   `createImageBitmap` gives);
//! - `{"kind": "image", "encoding": "file", "byteLength": n}`: a PNG,
//!   JPEG, WebP or GIF file, decoded by engines built with the `decode`
//!   feature (the Node addon);
//! - `{"kind": "video", "encoding": "rgba", "width": w, "height": h,
//!   "timestamps": [...], "duration": d, "byteLength": n}`: frames of RGBA
//!   pixels, one per timestamp (seconds), `duration` optional;
//! - `{"kind": "video", "encoding": "file", "frameByteLengths": [...],
//!   "timestamps": [...], "duration": d, "byteLength": n}`: one image file
//!   per frame.

use serde::Deserialize;
use serde_json::{Map, Value};
use webslm_core::size::product;
use webslm_core::{Image, Media, Video};
use webslm_models::MediaOptions;

use crate::error::BindingError;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MediaEntry {
    kind: String,
    encoding: String,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    byte_length: usize,
    #[serde(default)]
    timestamps: Vec<f64>,
    duration: Option<f64>,
    #[serde(default)]
    frame_byte_lengths: Vec<usize>,
}

/// Options of the images and videos of a generation: the `media` object of
/// the generation options.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MediaOptionsJs {
    /// Most video frames kept.
    pub max_frames: Option<usize>,
    /// Video frames kept per second.
    pub fps: Option<f64>,
    /// Longest image side, in place of the processor's.
    pub longest_edge: Option<usize>,
    /// Processor settings replacing the checkpoint's
    /// (`preprocessor_config.json` keys).
    #[serde(default)]
    pub processor: Map<String, Value>,
}

impl MediaOptionsJs {
    pub fn to_media_options(&self) -> Result<MediaOptions, BindingError> {
        if self.max_frames == Some(0) {
            return Err(BindingError::invalid_argument(
                "media.maxFrames must be positive",
            ));
        }
        if self.fps.is_some_and(|fps| !(fps > 0.0 && fps.is_finite())) {
            return Err(BindingError::invalid_argument(
                "media.fps must be a positive number",
            ));
        }
        if self.longest_edge == Some(0) {
            return Err(BindingError::invalid_argument(
                "media.longestEdge must be positive",
            ));
        }
        Ok(MediaOptions {
            max_frames: self.max_frames,
            fps: self.fps,
            longest_edge: self.longest_edge,
            overrides: self.processor.clone(),
        })
    }
}

fn decode_file(bytes: &[u8]) -> Result<Image, BindingError> {
    #[cfg(feature = "decode")]
    {
        Image::decode(bytes).map_err(|e| BindingError::invalid_argument(e.to_string()))
    }
    #[cfg(not(feature = "decode"))]
    {
        let _ = bytes;
        Err(BindingError::invalid_argument(
            "this engine takes decoded pixels: pass an ImageBitmap, ImageData, a canvas or { data, width, height } (image files are decoded by the native engine)",
        ))
    }
}

/// The sum of `lengths`, in 64 bits: in the `usize` of wasm32, lengths that
/// wrap would add up to the size of the data.
fn sum(lengths: impl Iterator<Item = usize>) -> u64 {
    lengths.fold(0, |n: u64, len| n.saturating_add(len as u64))
}

fn rgba(width: u32, height: u32, bytes: &[u8]) -> Result<Image, BindingError> {
    Image::from_rgba(width, height, bytes)
        .map_err(|e| BindingError::invalid_argument(e.to_string()))
}

/// Parses the images and videos of a `chat` call (see the module docs).
pub fn parse_media(meta_json: &str, data: &[u8]) -> Result<Vec<Media>, BindingError> {
    let entries: Vec<MediaEntry> = serde_json::from_str(meta_json)
        .map_err(|e| BindingError::invalid_argument(format!("invalid media: {e}")))?;
    let total = sum(entries.iter().map(|e| e.byte_length));
    if total != data.len() as u64 {
        return Err(BindingError::invalid_argument(format!(
            "the media describe {total} bytes, {} were passed",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(entries.len());
    let mut at = 0;
    for entry in entries {
        let bytes = &data[at..at + entry.byte_length];
        at += entry.byte_length;
        let media = match (entry.kind.as_str(), entry.encoding.as_str()) {
            ("image", "rgba") => Media::Image(rgba(entry.width, entry.height, bytes)?),
            ("image", "file") => Media::Image(decode_file(bytes)?),
            ("video", encoding @ ("rgba" | "file")) => {
                let n = entry.timestamps.len();
                if n == 0 {
                    return Err(BindingError::invalid_argument(
                        "a video needs at least one frame",
                    ));
                }
                let frames = if encoding == "rgba" {
                    let (w, h) = (entry.width as usize, entry.height as usize);
                    if bytes.is_empty() || bytes.len() as u64 != product(&[w, h, 4, n]) {
                        return Err(BindingError::invalid_argument(format!(
                            "{} bytes for {n} frames of {}x{}",
                            bytes.len(),
                            entry.width,
                            entry.height
                        )));
                    }
                    bytes
                        .chunks_exact(bytes.len() / n)
                        .map(|f| rgba(entry.width, entry.height, f))
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    if entry.frame_byte_lengths.len() != n
                        || sum(entry.frame_byte_lengths.iter().copied()) != bytes.len() as u64
                    {
                        return Err(BindingError::invalid_argument(
                            "frameByteLengths must hold one length per timestamp, summing to byteLength",
                        ));
                    }
                    let mut frames = Vec::with_capacity(n);
                    let mut start = 0;
                    for &len in &entry.frame_byte_lengths {
                        frames.push(decode_file(&bytes[start..start + len])?);
                        start += len;
                    }
                    frames
                };
                Media::Video(
                    Video::new(frames, entry.timestamps, entry.duration)
                        .map_err(|e| BindingError::invalid_argument(e.to_string()))?,
                )
            }
            (kind, encoding) => {
                return Err(BindingError::invalid_argument(format!(
                    "media of kind `{kind}` with encoding `{encoding}` (expected an image or a video, rgba or file)"
                )));
            }
        };
        out.push(media);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_images_and_videos() {
        let meta = r#"[
            {"kind": "image", "encoding": "rgba", "width": 2, "height": 1, "byteLength": 8},
            {"kind": "video", "encoding": "rgba", "width": 1, "height": 1,
             "timestamps": [0, 0.5], "duration": 1, "byteLength": 8}
        ]"#;
        let data = [255, 0, 0, 255, 0, 255, 0, 255, 1, 2, 3, 255, 4, 5, 6, 255];
        let media = parse_media(meta, &data).unwrap();
        let Media::Image(image) = &media[0] else {
            panic!("not an image")
        };
        assert_eq!(image.rgb(), [255, 0, 0, 0, 255, 0]);
        let Media::Video(video) = &media[1] else {
            panic!("not a video")
        };
        assert_eq!(video.frames.len(), 2);
        assert_eq!(video.timestamps, [0.0, 0.5]);
        assert_eq!(video.duration, Some(1.0));
        // Lengths must add up.
        assert!(parse_media(meta, &data[..12]).is_err());
        assert!(
            parse_media(
                r#"[{"kind": "audio", "encoding": "rgba", "byteLength": 0}]"#,
                &[]
            )
            .is_err()
        );
        assert!(parse_media("[]", &[]).unwrap().is_empty());
    }

    #[test]
    fn lengths_that_wrap_are_refused() {
        // The two lengths add up to 2^64: 0 in a 64-bit `usize`.
        let half = 1u64 << 63;
        for meta in [
            format!(
                r#"[{{"kind": "image", "encoding": "rgba", "width": 1, "height": 1, "byteLength": {half}}},
                    {{"kind": "image", "encoding": "rgba", "width": 1, "height": 1, "byteLength": {half}}}]"#
            ),
            // 65536 x 65536 pixels of 4 bytes are 0 bytes in 32 bits.
            r#"[{"kind": "image", "encoding": "rgba", "width": 65536, "height": 65536, "byteLength": 0}]"#.to_owned(),
            r#"[{"kind": "video", "encoding": "rgba", "width": 65536, "height": 65536,
                "timestamps": [0], "byteLength": 0}]"#.to_owned(),
            r#"[{"kind": "video", "encoding": "rgba", "width": 4294967295, "height": 4294967295,
                "timestamps": [0], "byteLength": 0}]"#.to_owned(),
        ] {
            assert!(parse_media(&meta, &[]).is_err(), "{meta}");
        }
    }

    #[test]
    fn media_options_are_checked() {
        let ok: MediaOptionsJs = serde_json::from_str(
            r#"{"maxFrames": 8, "fps": 1, "processor": {"max_image_tokens": 64}}"#,
        )
        .unwrap();
        let options = ok.to_media_options().unwrap();
        assert_eq!(options.max_frames, Some(8));
        assert_eq!(options.overrides["max_image_tokens"], 64);
        let bad: MediaOptionsJs = serde_json::from_str(r#"{"fps": 0}"#).unwrap();
        assert!(bad.to_media_options().is_err());
    }

    #[cfg(not(feature = "decode"))]
    #[test]
    fn files_need_the_decoder() {
        let meta = r#"[{"kind": "image", "encoding": "file", "byteLength": 3}]"#;
        assert!(parse_media(meta, &[1, 2, 3]).is_err());
    }
}
