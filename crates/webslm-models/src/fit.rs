//! Whether a model fits a device, which weight format to load it in, and
//! how fast it can decode, from [`MemoryEstimate`]s (no weights are read).
//!
//! The command-line tool measures the machine (memory, bandwidth) and the
//! GPU's limits; the browser package mirrors these rules in TypeScript
//! (`packages/webslm/src/fit.ts`) with `navigator.deviceMemory`, the
//! WebGPU adapter limits and `navigator.storage.estimate()`.
//!
//! - [`FitLevel::classify`]: under 80% of the usable memory a model
//!   fits; up to 100% it is tight (it loads, but a longer context or
//!   another application can push it over); beyond, it is too big. The
//!   thresholds are those of maxgfr/sift's `Regime::classify`.
//! - [`choose`]: the first format of the preference order that fits a
//!   device, trying every device before giving up on a format, then the
//!   first that is tight. Formats are tried outer, devices inner, so a
//!   model keeps its preferred precision as long as some device holds it.
//! - [`AUTO_FORMATS`]: what `--quant auto` / `quant: "auto"` tries, Q8_0
//!   then the 4-bit format: Q8_0 unless memory is short.

use webslm_core::WeightFormat;

use crate::memory::MemoryEstimate;

/// How a model's memory compares to what a device can hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FitLevel {
    /// Under 80% of the usable memory.
    Fits,
    /// Between 80% and 100%: it loads, with little room left.
    Tight,
    /// Above the usable memory, or one buffer above the device's largest.
    TooBig,
    /// The device does not say how much memory it has (discrete GPUs on
    /// Vulkan or DX12, browsers): only the largest buffer was checked.
    Unknown,
}

impl FitLevel {
    /// Classifies `needed` bytes against `usable` bytes (`None`: unknown).
    pub fn classify(needed: u64, usable: Option<u64>) -> Self {
        let Some(usable) = usable else {
            return Self::Unknown;
        };
        if usable == 0 {
            return Self::TooBig;
        }
        let ratio = needed as f64 / usable as f64;
        if ratio < 0.8 {
            Self::Fits
        } else if ratio <= 1.0 {
            Self::Tight
        } else {
            Self::TooBig
        }
    }

    /// Classifies an estimate against a device: its total against
    /// `usable`, and its largest buffer against `max_buffer`.
    pub fn of(estimate: &MemoryEstimate, usable: Option<u64>, max_buffer: Option<u64>) -> Self {
        if max_buffer.is_some_and(|max| estimate.largest_buffer > max) {
            return Self::TooBig;
        }
        Self::classify(estimate.total(), usable)
    }

    /// `"fits"`, `"tight"`, `"too big"` or `"unknown"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fits => "fits",
            Self::Tight => "tight",
            Self::TooBig => "too big",
            Self::Unknown => "unknown",
        }
    }

    /// Whether a model at this level is worth loading.
    pub fn loads(self) -> bool {
        self != Self::TooBig
    }
}

/// The formats `auto` tries, in order of preference.
pub const AUTO_FORMATS: [WeightFormat; 2] = [WeightFormat::Q8_0, WeightFormat::Q4];

/// Models with more parameters than this run on the GPU under `device:
/// "auto"` / `--device auto` (when a hardware adapter exists); smaller ones
/// decode about as fast on the CPU, without the GPU's per-step latency. The
/// same threshold in the browser, in Node and in the command-line tool.
pub const AUTO_GPU_MIN_PARAMETERS: u64 = 100_000_000;

/// One option for [`choose`]: a format on a device, and how it fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate<D> {
    pub format: WeightFormat,
    pub device: D,
    pub level: FitLevel,
}

/// Picks among `candidates`, listed in order of preference (formats outer,
/// devices inner): the first that fits (or whose fit is unknown), else the
/// first that is tight. `None` when every candidate is too big.
pub fn choose<D: Copy>(candidates: &[Candidate<D>]) -> Option<Candidate<D>> {
    candidates
        .iter()
        .find(|c| matches!(c.level, FitLevel::Fits | FitLevel::Unknown))
        .or_else(|| candidates.iter().find(|c| c.level == FitLevel::Tight))
        .copied()
}

/// A ceiling on decoded tokens per second at `bytes_per_second` of memory
/// bandwidth: decoding reads [`MemoryEstimate::decode_bytes`] per token.
pub fn decode_tokens_per_second(estimate: &MemoryEstimate, bytes_per_second: f64) -> f64 {
    if estimate.decode_bytes == 0 {
        return f64::INFINITY;
    }
    bytes_per_second / estimate.decode_bytes as f64
}

/// The longest context (at most `limit` positions) whose memory stays
/// under 80% of `usable` (the [`FitLevel::Fits`] range), or `None` when
/// even a short context does not fit. Exact for full-attention layers,
/// which grow with the context; the other caches are taken at their size
/// in `estimate`.
pub fn max_context(estimate: &MemoryEstimate, usable: u64, limit: usize) -> Option<usize> {
    let fixed = estimate
        .total()
        .saturating_sub(estimate.kv_per_token * estimate.context_length as u64);
    let room = (usable as f64 * 0.8) as u64;
    let free = room.checked_sub(fixed)?;
    let positions = match estimate.kv_per_token {
        0 => limit as u64,
        per_token => (free / per_token).min(limit as u64),
    };
    (positions >= 256.min(limit as u64)).then_some(positions as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(weights: u64, per_token: u64, context: usize) -> MemoryEstimate {
        MemoryEstimate {
            weights,
            kv_cache: per_token * context as u64,
            kv_per_token: per_token,
            activations: 0,
            largest_buffer: 1,
            context_length: context,
            decode_bytes: weights,
            ..MemoryEstimate::default()
        }
    }

    #[test]
    fn levels_split_at_80_and_100_percent() {
        let usable = Some(100);
        assert_eq!(FitLevel::classify(79, usable), FitLevel::Fits);
        assert_eq!(FitLevel::classify(80, usable), FitLevel::Tight);
        assert_eq!(FitLevel::classify(100, usable), FitLevel::Tight);
        assert_eq!(FitLevel::classify(101, usable), FitLevel::TooBig);
        assert_eq!(FitLevel::classify(1, Some(0)), FitLevel::TooBig);
        assert_eq!(FitLevel::classify(1 << 40, None), FitLevel::Unknown);
        assert!(FitLevel::Unknown.loads() && !FitLevel::TooBig.loads());
    }

    #[test]
    fn a_buffer_above_the_device_limit_is_too_big() {
        let e = MemoryEstimate {
            largest_buffer: 10,
            ..estimate(10, 0, 16)
        };
        assert_eq!(FitLevel::of(&e, Some(1000), Some(9)), FitLevel::TooBig);
        assert_eq!(FitLevel::of(&e, Some(1000), Some(10)), FitLevel::Fits);
        assert_eq!(FitLevel::of(&e, None, Some(10)), FitLevel::Unknown);
    }

    #[test]
    fn choice_keeps_the_format_before_the_device() {
        let c = |format, device, level| Candidate {
            format,
            device,
            level,
        };
        let q8 = WeightFormat::Q8_0;
        let q4 = WeightFormat::Q4;
        // q8 is too big for the GPU but fits the CPU: q8 on the CPU.
        let picked = choose(&[
            c(q8, "gpu", FitLevel::TooBig),
            c(q8, "cpu", FitLevel::Fits),
            c(q4, "gpu", FitLevel::Fits),
            c(q4, "cpu", FitLevel::Fits),
        ])
        .unwrap();
        assert_eq!((picked.format, picked.device), (q8, "cpu"));
        // q8 is only tight anywhere: q4 that fits wins.
        let picked =
            choose(&[c(q8, "cpu", FitLevel::Tight), c(q4, "cpu", FitLevel::Fits)]).unwrap();
        assert_eq!(picked.format, q4);
        // Nothing fits comfortably: the first tight one.
        let picked = choose(&[
            c(q8, "cpu", FitLevel::TooBig),
            c(q4, "cpu", FitLevel::Tight),
        ])
        .unwrap();
        assert_eq!(picked.format, q4);
        assert!(choose(&[c(q4, "cpu", FitLevel::TooBig)]).is_none());
        // A GPU of unknown memory is tried like one that fits.
        let picked = choose(&[
            c(q8, "gpu", FitLevel::Unknown),
            c(q8, "cpu", FitLevel::Fits),
        ])
        .unwrap();
        assert_eq!(picked.device, "gpu");
    }

    #[test]
    fn decode_speed_follows_bandwidth() {
        let e = estimate(1_000_000_000, 0, 16);
        assert_eq!(decode_tokens_per_second(&e, 100e9), 100.0);
    }

    #[test]
    fn longest_context_stays_in_the_fits_range() {
        // 100 bytes of weights, 1 byte per position, 1000 bytes usable:
        // 800 usable at 80%, 700 positions.
        let e = estimate(100, 1, 64);
        assert_eq!(max_context(&e, 1000, 4096), Some(700));
        assert_eq!(max_context(&e, 1000, 512), Some(512));
        assert_eq!(max_context(&e, 100, 4096), None);
        // No full-attention layer: the context costs nothing more.
        assert_eq!(max_context(&estimate(100, 0, 64), 1000, 4096), Some(4096));
    }
}
