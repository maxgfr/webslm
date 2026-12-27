//! Images and videos for vision-language models: image files decoded with
//! the `image` crate (PNG, JPEG, WebP, GIF), videos sampled with `ffmpeg`,
//! audio for speech models (WAV decoded natively, other formats with
//! `ffmpeg`),
//! and the `image_url` / `video_url` content parts of the server (`data:`
//! URLs, and `http(s):` URLs with `--allow-media-urls`, fetched from public
//! addresses only: see [`webslm_hub::fetch_public_url`]).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use webslm_core::{Audio, Image, Video};

/// Largest image or video the server downloads or decodes from a data URL.
pub const MAX_MEDIA_BYTES: u64 = 64 << 20;

/// Video frames sampled per second when none is asked for (the models'
/// processors keep at most this many: SmolVLM 1, Qwen3.5 2).
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;

/// Most frames sampled from a video when none is asked for.
pub const DEFAULT_MAX_FRAMES: usize = 32;

/// Longest side of the sampled frames: the processors scale frames down
/// further, and full-size frames would take hundreds of megabytes.
pub const VIDEO_CAPTURE_EDGE: u32 = 768;

/// An image file.
pub fn load_image(path: &Path) -> Result<Image, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Image::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Largest audio file the server reads (OpenAI's limit).
pub const MAX_AUDIO_BYTES: usize = 25 << 20;

/// Audio from the bytes of a file: a WAV file is decoded natively, any
/// other format by `ffmpeg` (to 16 kHz mono), which must be installed.
/// `name` is for messages.
pub fn decode_audio(bytes: &[u8], name: &str) -> Result<Audio, String> {
    if webslm_core::audio::is_wav(bytes) {
        return Audio::decode_wav(bytes).map_err(|e| format!("{name}: {e}"));
    }
    decode_with("ffmpeg", bytes, name)
}

fn decode_with(ffmpeg: &str, bytes: &[u8], name: &str) -> Result<Audio, String> {
    let mut child = Command::new(ffmpeg)
        .args(["-v", "error", "-nostdin"])
        // `cache:` keeps what it read in a temporary file, so that `ffmpeg`
        // can seek: an MP4 or M4A file usually ends with its index. Only
        // these protocols: the bytes may be a playlist naming other files.
        .args(["-protocol_whitelist", "cache,pipe"])
        .args(["-read_ahead_limit", "-1", "-i", "cache:pipe:0"])
        .args(["-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            format!(
                "{name} is not a WAV file; other formats are decoded with ffmpeg, which could not run ({e})"
            )
        })?;
    let mut stdin = child.stdin.take().ok_or("ffmpeg has no input")?;
    let input = bytes.to_vec();
    // Writes on another thread: ffmpeg's output would otherwise fill its
    // pipe while the input is still being written.
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&input);
    });
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    let _ = writer.join();
    if !output.status.success() {
        return Err(format!(
            "ffmpeg cannot read {name}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let samples = output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    Audio::new(samples, webslm_core::audio::SPEECH_SAMPLE_RATE).map_err(|e| e.to_string())
}

/// An audio file (see [`decode_audio`]).
pub fn load_audio(path: &Path) -> Result<Audio, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_audio(&bytes, &path.display().to_string())
}

/// The flag that lets `webslm serve` fetch `http(s):` media URLs.
pub const ALLOW_MEDIA_URLS_FLAG: &str = "--allow-media-urls";

/// Whether `url` is fetched over the network (`http:` or `https:`).
pub fn is_remote_url(url: &str) -> bool {
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// The bytes behind a `data:` URL (base64 or percent-encoded), or, when
/// `allow_remote`, an `http(s):` URL on a public address.
pub fn url_bytes(url: &str, allow_remote: bool) -> Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (header, data) = rest
            .split_once(',')
            .ok_or_else(|| "a data URL needs a comma before its data".to_owned())?;
        let bytes = if header.ends_with(";base64") {
            base64::engine::general_purpose::STANDARD
                .decode(data.trim())
                .map_err(|e| format!("invalid base64 in the data URL: {e}"))?
        } else {
            percent_decode(data)
        };
        if bytes.len() as u64 > MAX_MEDIA_BYTES {
            return Err(format!(
                "the data URL holds more than {} MiB",
                MAX_MEDIA_BYTES >> 20
            ));
        }
        return Ok(bytes);
    }
    if is_remote_url(url) {
        if !allow_remote {
            return Err(remote_refused());
        }
        return webslm_hub::fetch_public_url(url, MAX_MEDIA_BYTES).map_err(|e| e.to_string());
    }
    Err(format!(
        "unsupported URL `{}` (expected a data: or http(s): URL)",
        url.chars().take(48).collect::<String>()
    ))
}

/// Why an `http(s):` media URL is refused by default.
pub fn remote_refused() -> String {
    format!(
        "media URLs are fetched only when the server runs with {ALLOW_MEDIA_URLS_FLAG} (or WEBSLM_ALLOW_MEDIA_URLS=1); send the image or video as a data: URL"
    )
}

fn percent_decode(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

/// The image of an `image_url` part.
pub fn image_from_url(url: &str, allow_remote: bool) -> Result<Image, String> {
    Image::decode(&url_bytes(url, allow_remote)?).map_err(|e| e.to_string())
}

/// What `ffprobe` tells about a video.
struct Probe {
    width: u32,
    height: u32,
    duration: f64,
}

fn probe(path: &Path) -> Result<Probe, String> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("videos are sampled with ffmpeg; running ffprobe failed: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffprobe cannot read {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let json: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("unexpected ffprobe output: {e}"))?;
    let stream = &json["streams"][0];
    let dim = |key: &str| stream[key].as_u64().and_then(|v| u32::try_from(v).ok());
    let (Some(width), Some(height)) = (dim("width"), dim("height")) else {
        return Err(format!("{} has no video stream", path.display()));
    };
    let duration = json["format"]["duration"]
        .as_str()
        .and_then(|d| d.parse::<f64>().ok())
        .unwrap_or(0.0);
    Ok(Probe {
        width,
        height,
        duration,
    })
}

/// Frame size with the longest side at most [`VIDEO_CAPTURE_EDGE`], even
/// sides.
fn capture_size(width: u32, height: u32) -> (u32, u32) {
    let longest = width.max(height);
    if longest <= VIDEO_CAPTURE_EDGE {
        return (width.max(2) & !1, height.max(2) & !1);
    }
    let scale = f64::from(VIDEO_CAPTURE_EDGE) / f64::from(longest);
    let even = |v: u32| ((f64::from(v) * scale).round() as u32).max(2) & !1;
    (even(width), even(height))
}

/// Samples a video file with `ffmpeg`: `fps` frames per second (fewer when
/// that would exceed `max_frames`, spread over the whole video), scaled to
/// at most [`VIDEO_CAPTURE_EDGE`] pixels.
pub fn load_video(path: &Path, fps: f64, max_frames: usize) -> Result<Video, String> {
    if !(fps > 0.0 && fps.is_finite()) || max_frames == 0 {
        return Err("the video frame rate and frame count must be positive".to_owned());
    }
    let info = probe(path)?;
    let duration = info.duration;
    let rate = if duration > 0.0 && duration * fps > max_frames as f64 {
        max_frames as f64 / duration
    } else {
        fps
    };
    let (w, h) = capture_size(info.width, info.height);
    let output = output_of(
        Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(path)
            .args([
                "-vf",
                &format!("fps={rate},scale={w}:{h}:flags=bicubic"),
                "-frames:v",
                &max_frames.to_string(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]),
    )?;
    if !output.status.success() {
        return Err(format!(
            "ffmpeg cannot read {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let frame = (w as usize) * (h as usize) * 3;
    let frames: Vec<Image> = output
        .stdout
        .chunks_exact(frame)
        .map(|f| Image::from_rgb(w, h, f.to_vec()))
        .collect::<webslm_core::Result<_>>()
        .map_err(|e| e.to_string())?;
    if frames.is_empty() {
        return Err(format!("no frame could be read from {}", path.display()));
    }
    // `fps=` emits the frame of each 1/rate slot, from the start.
    let timestamps = (0..frames.len()).map(|i| i as f64 / rate).collect();
    let duration = (duration > 0.0).then_some(duration);
    Video::new(frames, timestamps, duration).map_err(|e| e.to_string())
}

/// Samples the video behind a `data:` or `http(s):` URL (written to a
/// temporary file for `ffmpeg`).
pub fn video_from_url(
    url: &str,
    allow_remote: bool,
    fps: f64,
    max_frames: usize,
) -> Result<Video, String> {
    let bytes = url_bytes(url, allow_remote)?;
    let file = TemporaryFile::new(&bytes).map_err(|e| format!("temporary video file: {e}"))?;
    load_video(file.path(), fps, max_frames)
}

/// A file of its own for each caller, removed when dropped.
struct TemporaryFile(PathBuf);

impl TemporaryFile {
    fn new(bytes: &[u8]) -> std::io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "webslm-video-{}-{}-{:x}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut out = options.open(&path)?;
        let file = Self(path);
        out.write_all(bytes)?;
        Ok(file)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Runs `ffmpeg` to its end. Its frames and its errors are read together: a
/// damaged video has more errors to report than a pipe holds, and `ffmpeg`
/// waits for them to be read.
fn output_of(command: &mut Command) -> Result<Output, String> {
    command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("videos are sampled with ffmpeg; running it failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn many_errors_do_not_block_the_frames() {
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let script = "head -c 300000 /dev/zero >&2; printf frames";
            let _ = done.send(output_of(Command::new("sh").args(["-c", script])));
        });
        let output = finished
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("still waiting for the frames")
            .unwrap();
        assert_eq!(output.stdout, b"frames");
        assert_eq!(output.stderr.len(), 300_000);
    }

    /// An M4A file usually ends with its index: `ffmpeg` has to seek in it,
    /// which it cannot do in a bare pipe.
    #[cfg(unix)]
    #[test]
    fn ffmpeg_can_seek_in_the_audio() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = std::env::temp_dir().join(format!("webslm-media-audio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ffmpeg = dir.join("ffmpeg");
        // Stands for `ffmpeg`: "decodes" its input when it may seek in it.
        let script = "#!/bin/sh\ncase \"$*\" in\n\
            *'-read_ahead_limit -1 -i cache:pipe:0 '*) cat;;\n\
            *) echo 'moov atom not found' >&2; exit 1;;\nesac\n";
        std::fs::write(&ffmpeg, script).unwrap();
        std::fs::set_permissions(&ffmpeg, std::fs::Permissions::from_mode(0o755)).unwrap();
        let audio = decode_with(ffmpeg.to_str().unwrap(), &0.5f32.to_le_bytes(), "a.m4a");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(audio.unwrap().samples, [0.5]);
    }

    /// The same video sent twice at once is two files.
    #[test]
    fn temporary_files_are_private() {
        let first = TemporaryFile::new(b"video").unwrap();
        let second = TemporaryFile::new(b"video").unwrap();
        assert_ne!(first.path(), second.path());
        let path = first.path().to_owned();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        drop(first);
        assert!(!path.exists());
        assert_eq!(std::fs::read(second.path()).unwrap(), b"video");
    }

    /// A 2x1 PNG: a red and a green pixel.
    fn png() -> Vec<u8> {
        let image = image::RgbImage::from_raw(2, 1, vec![255, 0, 0, 0, 255, 0]).unwrap();
        let mut out = std::io::Cursor::new(Vec::new());
        image.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn decodes_data_urls() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(png());
        let image = image_from_url(&format!("data:image/png;base64,{b64}"), false).unwrap();
        assert_eq!((image.width(), image.height()), (2, 1));
        assert_eq!(image.rgb(), [255, 0, 0, 0, 255, 0]);
        assert_eq!(Image::read_size(&png()).unwrap(), (2, 1));
        assert!(Image::read_size(b"not an image").is_err());
        assert_eq!(url_bytes("data:text/plain,a%20b", false).unwrap(), b"a b");
        assert!(url_bytes("file:///etc/passwd", true).is_err());
        assert!(url_bytes("data:image/png;base64", false).is_err());
    }

    #[test]
    fn remote_urls_are_off_by_default() {
        for url in ["https://example.com/a.png", "HTTP://example.com/a.png"] {
            assert!(is_remote_url(url));
            let error = url_bytes(url, false).unwrap_err();
            assert!(error.contains(ALLOW_MEDIA_URLS_FLAG), "{error}");
        }
        assert!(!is_remote_url("data:image/png;base64,AAAA"));
        // Allowed, internal addresses are still refused (before connecting).
        let error = url_bytes("http://127.0.0.1:9/a.png", true).unwrap_err();
        assert!(error.contains("non-public"), "{error}");
    }

    #[test]
    fn capture_keeps_even_sides_under_the_cap() {
        assert_eq!(capture_size(320, 240), (320, 240));
        assert_eq!(capture_size(1920, 1080), (768, 432));
        assert_eq!(capture_size(1081, 1921), (432, 768));
    }
}
