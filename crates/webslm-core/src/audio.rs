//! Audio for speech models: mono PCM, WAV files, resampling, and Whisper's
//! log-mel features.
//!
//! - [`Audio`]: mono `f32` samples in `[-1, 1]` at a sample rate, built
//!   from samples (interleaved channels are averaged) or decoded from a
//!   WAV file ([`Audio::decode_wav`]: integer PCM of 8 to 32 bits, 32- and
//!   64-bit float, `WAVE_FORMAT_EXTENSIBLE`). Compressed formats are
//!   decoded by the host (`AudioContext` in browsers, `ffmpeg` for the
//!   command-line tool).
//! - [`resample`]: band-limited resampling (a Kaiser-windowed sinc), to
//!   bring any rate to the 16 kHz speech models read.
//! - [`MelExtractor`]: the log-mel spectrogram of `transformers`'
//!   `WhisperFeatureExtractor` (80 or 128 bins, a 400-point STFT every 160
//!   samples over 30 s, Slaney mel filters, `log10` clamped to 8 below its
//!   maximum, then `(x + 4) / 4`).

use std::f64::consts::PI;

use crate::error::{Error, Result};

/// The sample rate of Whisper and of most speech models.
pub const SPEECH_SAMPLE_RATE: u32 = 16_000;

fn audio_error(reason: impl Into<String>) -> Error {
    Error::Audio(reason.into())
}

/// Mono audio: samples in `[-1, 1]` at `sample_rate` Hz.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// The samples, one per tick.
    pub samples: Vec<f32>,
    /// Samples per second.
    pub sample_rate: u32,
}

impl Audio {
    /// Mono audio from its samples.
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Result<Self> {
        if sample_rate == 0 {
            return Err(audio_error("a sample rate of 0 Hz"));
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(audio_error("a sample is not a finite number"));
        }
        Ok(Self {
            samples,
            sample_rate,
        })
    }

    /// Mono audio from `channels` interleaved channels, averaged.
    pub fn from_interleaved(samples: &[f32], channels: usize, sample_rate: u32) -> Result<Self> {
        if channels == 0 {
            return Err(audio_error("audio with no channel"));
        }
        if !samples.len().is_multiple_of(channels) {
            return Err(audio_error(format!(
                "{} interleaved samples for {channels} channels",
                samples.len()
            )));
        }
        let mono = if channels == 1 {
            samples.to_vec()
        } else {
            let scale = 1.0 / channels as f32;
            samples
                .chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f32>() * scale)
                .collect()
        };
        Self::new(mono, sample_rate)
    }

    /// Length in seconds.
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }

    /// The same audio at `sample_rate` Hz (see [`resample`]).
    pub fn resampled(&self, sample_rate: u32) -> Result<Self> {
        if sample_rate == 0 {
            return Err(audio_error("a sample rate of 0 Hz"));
        }
        Ok(Self {
            samples: resample(&self.samples, self.sample_rate, sample_rate),
            sample_rate,
        })
    }

    /// Decodes a WAV file (RIFF): integer PCM of 8, 16, 24 or 32 bits,
    /// IEEE float of 32 or 64 bits, plain or `WAVE_FORMAT_EXTENSIBLE`;
    /// channels are averaged. Integers are scaled to `[-1, 1)` by
    /// `2^(bits - 1)` (8-bit samples are unsigned around 128).
    pub fn decode_wav(bytes: &[u8]) -> Result<Self> {
        if !is_wav(bytes) {
            return Err(audio_error("not a WAV file (no RIFF/WAVE header)"));
        }
        let mut format: Option<WavFormat> = None;
        let mut at = 12;
        while at + 8 <= bytes.len() {
            let id = &bytes[at..at + 4];
            let size =
                u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]])
                    as usize;
            let body = at + 8;
            if id == b"fmt " {
                let chunk = bytes
                    .get(body..body.saturating_add(size))
                    .ok_or_else(|| audio_error("the WAV `fmt ` chunk is truncated"))?;
                format = Some(WavFormat::parse(chunk)?);
            } else if id == b"data" {
                let format =
                    format.ok_or_else(|| audio_error("the WAV `data` chunk precedes `fmt `"))?;
                // Streamed files may declare a size past the end (or
                // 0xFFFFFFFF): read what is there.
                let end = body.saturating_add(size).min(bytes.len());
                return format.decode(&bytes[body..end]);
            }
            // Chunks are padded to an even size.
            at = body.saturating_add(size).saturating_add(size & 1);
        }
        Err(audio_error("the WAV file has no `data` chunk"))
    }
}

/// Whether `bytes` start like a WAV file (`RIFF....WAVE`).
pub fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

#[derive(Debug, Clone, Copy)]
struct WavFormat {
    float: bool,
    channels: usize,
    sample_rate: u32,
    bits: u16,
}

impl WavFormat {
    fn parse(chunk: &[u8]) -> Result<Self> {
        if chunk.len() < 16 {
            return Err(audio_error("the WAV `fmt ` chunk is too short"));
        }
        let u16_at = |i: usize| u16::from_le_bytes([chunk[i], chunk[i + 1]]);
        let mut tag = u16_at(0);
        let channels = usize::from(u16_at(2));
        let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let bits = u16_at(14);
        // WAVE_FORMAT_EXTENSIBLE: the real format is the first two bytes
        // of the sub-format GUID.
        if tag == 0xFFFE {
            if chunk.len() < 26 {
                return Err(audio_error("the WAV extensible format is truncated"));
            }
            tag = u16_at(24);
        }
        let float = match (tag, bits) {
            (1, 8 | 16 | 24 | 32) => false,
            (3, 32 | 64) => true,
            _ => {
                return Err(audio_error(format!(
                    "unsupported WAV encoding (format tag {tag}, {bits} bits): \
                     integer PCM or float only"
                )));
            }
        };
        if channels == 0 || sample_rate == 0 {
            return Err(audio_error(format!(
                "a WAV file of {channels} channels at {sample_rate} Hz"
            )));
        }
        Ok(Self {
            float,
            channels,
            sample_rate,
            bits,
        })
    }

    fn decode(self, data: &[u8]) -> Result<Audio> {
        let width = usize::from(self.bits / 8);
        let frame = width * self.channels;
        let usable = data.len() - data.len() % frame;
        let data = &data[..usable];
        let samples: Vec<f32> = match (self.float, self.bits) {
            (false, 8) => data
                .iter()
                .map(|&b| (f32::from(b) - 128.0) / 128.0)
                .collect(),
            (false, 16) => data
                .chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect(),
            (false, 24) => data
                .chunks_exact(3)
                .map(|c| {
                    let v = i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8;
                    v as f32 / 8_388_608.0
                })
                .collect(),
            (false, _) => data
                .chunks_exact(4)
                .map(|c| {
                    (f64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])) / 2_147_483_648.0)
                        as f32
                })
                .collect(),
            (true, 32) => data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            (true, _) => data
                .chunks_exact(8)
                .map(|c| {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                })
                .collect(),
        };
        Audio::from_interleaved(&samples, self.channels, self.sample_rate)
    }
}

// ---- Resampling -----------------------------------------------------------

/// Zero crossings of the sinc on each side of the kernel.
const SINC_ZEROS: usize = 24;
/// Kernel table entries per zero crossing (values in between are linearly
/// interpolated).
const SINC_RESOLUTION: usize = 512;
/// Kaiser window parameter (about 90 dB of stop-band attenuation).
const KAISER_BETA: f64 = 9.0;

/// The modified Bessel function of the first kind, order 0.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..64 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The Kaiser-windowed sinc `sinc(x) · w(x / zeros)` on `0..=zeros`,
/// sampled `SINC_RESOLUTION` times per unit.
fn sinc_table() -> Vec<f64> {
    let n = SINC_ZEROS * SINC_RESOLUTION;
    let norm = bessel_i0(KAISER_BETA);
    (0..=n + 1)
        .map(|i| {
            let x = i as f64 / SINC_RESOLUTION as f64;
            if x >= SINC_ZEROS as f64 {
                return 0.0;
            }
            let sinc = if i == 0 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            let r = x / SINC_ZEROS as f64;
            sinc * bessel_i0(KAISER_BETA * (1.0 - r * r).sqrt()) / norm
        })
        .collect()
}

/// Resamples `samples` from `from` Hz to `to` Hz with a Kaiser-windowed
/// sinc (24 zero crossings, cut at the lower of the two Nyquist
/// frequencies). Output sample `i` sits at input time `i · from / to`; the
/// output has `ceil(len · to / from)` samples. Rates that are equal return
/// the samples unchanged.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() || from == 0 || to == 0 {
        return samples.to_vec();
    }
    let table = sinc_table();
    let ratio = f64::from(to) / f64::from(from);
    // Cutoff relative to the input's Nyquist frequency.
    let cutoff = ratio.min(1.0);
    // Half-width of the kernel in input samples.
    let half_width = SINC_ZEROS as f64 / cutoff;
    let out_len = (samples.len() as u64 * u64::from(to)).div_ceil(u64::from(from)) as usize;
    let step = f64::from(from) / f64::from(to);
    let kernel = |d: f64| -> f64 {
        let x = (d * cutoff).abs() * SINC_RESOLUTION as f64;
        let i = x as usize;
        if i + 1 >= table.len() {
            return 0.0;
        }
        let frac = x - i as f64;
        table[i] + (table[i + 1] - table[i]) * frac
    };
    let last = samples.len() as i64 - 1;
    (0..out_len)
        .map(|i| {
            let t = i as f64 * step;
            let lo = ((t - half_width).ceil() as i64).max(0);
            let hi = ((t + half_width).floor() as i64).min(last);
            let mut acc = 0.0f64;
            for k in lo..=hi {
                acc += f64::from(samples[k as usize]) * kernel(t - k as f64);
            }
            (acc * cutoff) as f32
        })
        .collect()
}

// ---- FFT ------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

/// A mixed-radix decimation-in-time FFT of a fixed length.
#[derive(Debug, Clone)]
struct Fft {
    n: usize,
    /// `e^{-2πik/n}` for `k` in `0..n`.
    twiddles: Vec<Complex>,
    /// Prime factors of `n`, smallest first.
    factors: Vec<usize>,
}

impl Fft {
    fn new(n: usize) -> Self {
        let twiddles = (0..n)
            .map(|k| {
                let a = -2.0 * PI * k as f64 / n as f64;
                Complex {
                    re: a.cos(),
                    im: a.sin(),
                }
            })
            .collect();
        let mut factors = Vec::new();
        let mut rest = n;
        let mut p = 2;
        while rest > 1 {
            while rest.is_multiple_of(p) {
                factors.push(p);
                rest /= p;
            }
            p += 1;
        }
        Self {
            n,
            twiddles,
            factors,
        }
    }

    /// The DFT of `input` (`n` values) into `output`.
    fn run(&self, input: &[Complex], output: &mut [Complex], scratch: &mut Vec<Complex>) {
        self.step(input, 0, 1, output, 0, scratch);
    }

    /// DFT of the `len = output.len()` values `input[offset + i · stride]`.
    fn step(
        &self,
        input: &[Complex],
        offset: usize,
        stride: usize,
        output: &mut [Complex],
        depth: usize,
        scratch: &mut Vec<Complex>,
    ) {
        let len = output.len();
        if len == 1 {
            output[0] = input[offset];
            return;
        }
        let p = self.factors[depth];
        let m = len / p;
        // Sub-transforms of the p decimated sequences, side by side.
        for q in 0..p {
            self.step(
                input,
                offset + q * stride,
                stride * p,
                &mut output[q * m..(q + 1) * m],
                depth + 1,
                scratch,
            );
        }
        // Butterflies: X[k + r m] = Σ_q W_len^{q (k + r m)} Y_q[k].
        scratch.clear();
        scratch.extend_from_slice(output);
        let unit = self.n / len;
        for k in 0..m {
            for r in 0..p {
                let idx = k + r * m;
                let mut acc = Complex::default();
                for q in 0..p {
                    let w = self.twiddles[(q * idx % len) * unit];
                    let y = scratch[q * m + k];
                    let t = y.mul(w);
                    acc.re += t.re;
                    acc.im += t.im;
                }
                output[idx] = acc;
            }
        }
    }
}

// ---- Log-mel features -----------------------------------------------------

/// Settings of [`MelExtractor`], as `preprocessor_config.json` gives them.
#[derive(Debug, Clone, PartialEq)]
pub struct MelConfig {
    /// Mel bins (`feature_size`: 80, or 128 for Whisper large-v3).
    pub n_mels: usize,
    /// STFT size (`n_fft`, 400).
    pub n_fft: usize,
    /// Samples between frames (`hop_length`, 160).
    pub hop_length: usize,
    /// Samples per second (`sampling_rate`, 16000).
    pub sample_rate: u32,
    /// Samples of one window (`n_samples`, 30 s): shorter audio is padded
    /// with zeros, longer audio cut.
    pub n_samples: usize,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self::whisper(80)
    }
}

impl MelConfig {
    /// Whisper's settings with `n_mels` bins.
    pub fn whisper(n_mels: usize) -> Self {
        Self {
            n_mels,
            n_fft: 400,
            hop_length: 160,
            sample_rate: SPEECH_SAMPLE_RATE,
            n_samples: 30 * SPEECH_SAMPLE_RATE as usize,
        }
    }

    /// Reads `preprocessor_config.json` (missing fields keep Whisper's
    /// values).
    pub fn from_preprocessor_json(bytes: &[u8]) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::InvalidFile {
                file: "preprocessor_config.json".to_owned(),
                reason: e.to_string(),
            })?;
        let get = |key: &str| json.get(key).and_then(serde_json::Value::as_u64);
        let mut config = Self::whisper(get("feature_size").unwrap_or(80) as usize);
        if let Some(v) = get("n_fft") {
            config.n_fft = v as usize;
        }
        if let Some(v) = get("hop_length") {
            config.hop_length = v as usize;
        }
        if let Some(v) = get("sampling_rate") {
            config.sample_rate = v as u32;
        }
        if let Some(v) = get("n_samples") {
            config.n_samples = v as usize;
        } else if let Some(v) = get("chunk_length") {
            config.n_samples = v as usize * config.sample_rate as usize;
        }
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<()> {
        if self.n_mels == 0
            || self.n_fft < 2
            || self.hop_length == 0
            || self.sample_rate == 0
            || self.n_samples < self.n_fft
        {
            return Err(audio_error(format!("unusable mel settings {self:?}")));
        }
        Ok(())
    }

    /// Frames of one window: `n_samples / hop_length` (3000 for 30 s).
    pub fn frames(&self) -> usize {
        self.n_samples / self.hop_length
    }

    /// Frequency bins of the STFT (`n_fft / 2 + 1`).
    pub fn frequency_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }
}

/// Log-mel features, mel-major: `n_mels` rows of `frames` values (the
/// layout of `input_features[0]` in `transformers`).
#[derive(Debug, Clone, PartialEq)]
pub struct MelFeatures {
    /// `n_mels * frames` values.
    pub data: Vec<f32>,
    /// Mel bins (rows).
    pub n_mels: usize,
    /// Frames (columns).
    pub frames: usize,
}

impl MelFeatures {
    /// Value of bin `mel` at frame `frame`.
    pub fn get(&self, mel: usize, frame: usize) -> f32 {
        self.data[mel * self.frames + frame]
    }

    /// The features time-major (`frames` rows of `n_mels` values), the
    /// layout a model's first convolution reads.
    pub fn time_major(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.data.len()];
        for (mel, row) in self.data.chunks_exact(self.frames).enumerate() {
            for (frame, &v) in row.iter().enumerate() {
                out[frame * self.n_mels + mel] = v;
            }
        }
        out
    }
}

/// Mel scale of Slaney's Auditory Toolbox (linear below 1 kHz, logarithmic
/// above), as `transformers.audio_utils.hertz_to_mel(mel_scale="slaney")`.
fn hertz_to_mel(hz: f64) -> f64 {
    let (min_log_hz, min_log_mel) = (1000.0, 15.0);
    let logstep = 27.0 / 6.4f64.ln();
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() * logstep
    } else {
        3.0 * hz / 200.0
    }
}

fn mel_to_hertz(mel: f64) -> f64 {
    let (min_log_hz, min_log_mel) = (1000.0, 15.0);
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Triangular Slaney-normalized mel filters from 0 Hz to `max_hz`,
/// `filters[bin * n_mels + mel]` (`transformers.audio_utils.mel_filter_bank`
/// with `norm="slaney", mel_scale="slaney"`).
pub fn mel_filter_bank(
    frequency_bins: usize,
    n_mels: usize,
    max_hz: f64,
    sample_rate: u32,
) -> Vec<f64> {
    let (mel_min, mel_max) = (hertz_to_mel(0.0), hertz_to_mel(max_hz));
    // n_mels + 2 points evenly spaced in mel (`np.linspace`).
    let points = n_mels + 2;
    let filter_hz: Vec<f64> = (0..points)
        .map(|i| {
            let mel = if i == points - 1 {
                mel_max
            } else {
                mel_min + (mel_max - mel_min) * i as f64 / (points - 1) as f64
            };
            mel_to_hertz(mel)
        })
        .collect();
    let nyquist = f64::from(sample_rate / 2);
    let fft_hz: Vec<f64> = (0..frequency_bins)
        .map(|i| {
            if i == frequency_bins - 1 {
                nyquist
            } else {
                nyquist * i as f64 / (frequency_bins - 1) as f64
            }
        })
        .collect();
    let mut filters = vec![0f64; frequency_bins * n_mels];
    for (bin, &f) in fft_hz.iter().enumerate() {
        for mel in 0..n_mels {
            let down = -(filter_hz[mel] - f) / (filter_hz[mel + 1] - filter_hz[mel]);
            let up = (filter_hz[mel + 2] - f) / (filter_hz[mel + 2] - filter_hz[mel + 1]);
            let enorm = 2.0 / (filter_hz[mel + 2] - filter_hz[mel]);
            filters[bin * n_mels + mel] = down.min(up).max(0.0) * enorm;
        }
    }
    filters
}

/// Computes Whisper's log-mel features (see the [module docs](self)).
#[derive(Debug, Clone)]
pub struct MelExtractor {
    config: MelConfig,
    /// Periodic Hann window of `n_fft` points.
    window: Vec<f64>,
    /// `[frequency_bins, n_mels]`.
    filters: Vec<f64>,
    fft: Fft,
}

impl MelExtractor {
    /// An extractor with `config`'s settings.
    pub fn new(config: MelConfig) -> Result<Self> {
        config.check()?;
        let n = config.n_fft;
        let window = (0..n)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
            .collect();
        let filters = mel_filter_bank(
            config.frequency_bins(),
            config.n_mels,
            8000.0,
            config.sample_rate,
        );
        Ok(Self {
            fft: Fft::new(n),
            config,
            window,
            filters,
        })
    }

    /// The settings.
    pub fn config(&self) -> &MelConfig {
        &self.config
    }

    /// Features of one window of `samples` (at the configured rate): padded
    /// with zeros or cut to `n_samples`, framed with reflect padding
    /// (`center=True`), the last frame dropped.
    pub fn extract(&self, samples: &[f32]) -> MelFeatures {
        let c = &self.config;
        let n_samples = c.n_samples;
        let mut wave = vec![0f64; n_samples];
        for (w, &s) in wave.iter_mut().zip(samples) {
            *w = f64::from(s);
        }
        let half = c.n_fft / 2;
        // Reflect padding: x[-i] = x[i], x[n - 1 + i] = x[n - 1 - i].
        let at = |i: isize| -> f64 {
            let n = n_samples as isize;
            let j = if i < 0 {
                -i
            } else if i >= n {
                2 * (n - 1) - i
            } else {
                i
            };
            wave[j.clamp(0, n - 1) as usize]
        };
        let frames = c.frames();
        let bins = c.frequency_bins();
        let n_mels = c.n_mels;
        let mut mel = vec![0f64; n_mels * frames];
        let mut input = vec![Complex::default(); c.n_fft];
        let mut output = vec![Complex::default(); c.n_fft];
        let mut scratch = Vec::with_capacity(c.n_fft);
        let mut power = vec![0f64; bins];
        for frame in 0..frames {
            let start = (frame * c.hop_length) as isize - half as isize;
            for (i, slot) in input.iter_mut().enumerate() {
                *slot = Complex {
                    re: at(start + i as isize) * self.window[i],
                    im: 0.0,
                };
            }
            self.fft.run(&input, &mut output, &mut scratch);
            for (p, o) in power.iter_mut().zip(&output) {
                *p = o.re * o.re + o.im * o.im;
            }
            for (bin, &p) in power.iter().enumerate() {
                if p == 0.0 {
                    continue;
                }
                let filters = &self.filters[bin * n_mels..(bin + 1) * n_mels];
                for (m, &f) in filters.iter().enumerate() {
                    mel[m * frames + frame] += f * p;
                }
            }
        }
        let mut max = f64::NEG_INFINITY;
        for v in &mut mel {
            *v = v.max(1e-10).log10();
            max = max.max(*v);
        }
        let floor = max - 8.0;
        let data = mel
            .iter()
            .map(|&v| ((v.max(floor) + 4.0) / 4.0) as f32)
            .collect();
        MelFeatures {
            data,
            n_mels,
            frames,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        let block = channels * bits / 8;
        out.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
        out.extend_from_slice(&block.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        // An unknown chunk of odd size, skipped with its pad byte.
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&[1, 2, 3, 0]);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn decodes_wav_encodings() {
        let pcm16: Vec<u8> = [0i16, 16384, -32768, 32767]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let a = Audio::decode_wav(&wav(1, 1, 16000, 16, &pcm16)).unwrap();
        assert_eq!(a.sample_rate, 16000);
        assert_eq!(a.samples, [0.0, 0.5, -1.0, 32767.0 / 32768.0]);
        // Stereo frames are averaged.
        let a = Audio::decode_wav(&wav(1, 2, 8000, 16, &pcm16)).unwrap();
        assert_eq!(a.samples, [0.25, -0.5 + 32767.0 / 65536.0]);
        // 8-bit unsigned, 24-bit, float.
        let a = Audio::decode_wav(&wav(1, 1, 8000, 8, &[128, 192, 0])).unwrap();
        assert_eq!(a.samples, [0.0, 0.5, -1.0]);
        let a = Audio::decode_wav(&wav(1, 1, 8000, 24, &[0, 0, 0x40, 0, 0, 0x80])).unwrap();
        assert_eq!(a.samples, [0.5, -1.0]);
        let floats: Vec<u8> = [0.25f32, -0.75]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let a = Audio::decode_wav(&wav(3, 1, 8000, 32, &floats)).unwrap();
        assert_eq!(a.samples, [0.25, -0.75]);
        // A truncated data chunk keeps whole frames.
        let mut bytes = wav(1, 1, 16000, 16, &pcm16);
        bytes.truncate(bytes.len() - 1);
        assert_eq!(Audio::decode_wav(&bytes).unwrap().samples.len(), 3);
        assert!(Audio::decode_wav(b"RIFF\0\0\0\0WAVE").is_err());
        assert!(Audio::decode_wav(&wav(2, 1, 8000, 4, &[0])).is_err());
        assert!(!is_wav(b"OggS"));
    }

    #[test]
    fn fft_matches_the_dft() {
        for n in [1, 2, 5, 8, 12, 400] {
            let fft = Fft::new(n);
            let input: Vec<Complex> = (0..n)
                .map(|i| Complex {
                    re: ((i * 7 + 3) % 11) as f64 - 5.0,
                    im: ((i * 3) % 5) as f64,
                })
                .collect();
            let mut out = vec![Complex::default(); n];
            fft.run(&input, &mut out, &mut Vec::new());
            for (k, o) in out.iter().enumerate() {
                let (mut re, mut im) = (0.0, 0.0);
                for (j, x) in input.iter().enumerate() {
                    let a = -2.0 * PI * (j * k) as f64 / n as f64;
                    re += x.re * a.cos() - x.im * a.sin();
                    im += x.re * a.sin() + x.im * a.cos();
                }
                assert!(
                    (o.re - re).abs() < 1e-9 && (o.im - im).abs() < 1e-9,
                    "{n} {k}"
                );
            }
        }
    }

    #[test]
    fn mel_filters_follow_transformers() {
        // Values of transformers' mel_filter_bank(201, n, 0, 8000, 16000,
        // "slaney", "slaney") (float64).
        let f = mel_filter_bank(201, 80, 8000.0, 16000);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-15 + 1e-12 * b.abs();
        assert!(close(f[80], 0.024_862_593_984_176_087));
        assert!(close(f[100 * 80 + 61], 0.000_335_886_220_250_977_1));
        assert!(close(f[100 * 80 + 62], 0.006_172_718_498_657_561));
        assert!(close(f[150 * 80 + 72], 0.002_193_423_129_976_048));
        assert!(close(f[150 * 80 + 73], 0.002_146_943_929_526_49));
        assert_eq!(f[0], 0.0);
        let g = mel_filter_bank(201, 128, 8000.0, 16000);
        assert!(close(g[150 * 128 + 116], 0.006_443_682_645_083_771));
        assert!(close(g[150 * 128 + 117], 0.000_467_493_515_618_287_5));
        assert_eq!(g[150 * 128 + 115], 0.0);
        // Every filter has some weight; nothing above 8 kHz is negative.
        for mel in 0..80 {
            assert!((0..201).map(|b| f[b * 80 + mel]).sum::<f64>() > 0.0);
        }
        assert!(f.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn silence_and_tone_features() {
        let mel = MelExtractor::new(MelConfig::whisper(80)).unwrap();
        let silence = mel.extract(&[]);
        assert_eq!((silence.n_mels, silence.frames), (80, 3000));
        // log10(1e-10) everywhere, so the floor is the max: (-10 + 4) / 4.
        assert!(silence.data.iter().all(|&v| v == -1.5));
        // A 1 kHz tone: its strongest bin is the mel filter around 1 kHz
        // (mel 15 in Slaney's scale, bin 15 · 80 / mel(8000) ≈ 26).
        let tone: Vec<f32> = (0..16000)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / 16000.0).sin() as f32 * 0.5)
            .collect();
        let f = mel.extract(&tone);
        let col: Vec<f32> = (0..80).map(|m| f.get(m, 50)).collect();
        let best = (0..80).max_by(|&a, &b| col[a].total_cmp(&col[b])).unwrap();
        let expected = (15.0 * 79.0 / hertz_to_mel(8000.0)).round() as usize;
        assert!(best.abs_diff(expected) <= 1, "{best} vs {expected}");
        let t = f.time_major();
        assert_eq!(t[50 * 80 + best], f.get(best, 50));
    }

    #[test]
    fn resampling_keeps_a_tone() {
        let tone = |rate: u32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * PI * 440.0 * i as f64 / f64::from(rate)).sin() as f32)
                .collect()
        };
        for from in [8000, 22050, 44100, 48000] {
            let input = tone(from, from as usize);
            let out = resample(&input, from, 16000);
            assert_eq!(out.len(), 16000);
            let expected = tone(16000, 16000);
            // Away from the edges, the 440 Hz tone is reproduced.
            let err = out[400..15600]
                .iter()
                .zip(&expected[400..15600])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 2e-3, "{from}: {err}");
        }
        // A tone above the new Nyquist frequency is filtered out.
        let high: Vec<f32> = (0..48000)
            .map(|i| (2.0 * PI * 12000.0 * i as f64 / 48000.0).sin() as f32)
            .collect();
        let out = resample(&high, 48000, 16000);
        let peak = out[400..15600].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak < 1e-3, "{peak}");
        assert_eq!(resample(&[0.5, 0.25], 16000, 16000), [0.5, 0.25]);
    }
}
