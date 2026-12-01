//! Instruction sets the CPU kernels are written for, and their detection.
//!
//! Natively the best set is detected once at run time
//! (`is_x86_feature_detected!`, `is_aarch64_feature_detected!`). In wasm32
//! the set is fixed when compiling: `simd128` (and `relaxed-simd`) target
//! features select the SIMD128 (and relaxed SIMD) kernels.
//!
//! The `WEBSLM_CPU_KERNELS` environment variable (natively) overrides the
//! default choice with one of the [`Isa::name`]s, to run tests or
//! benchmarks on a lower tier.

use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

/// Environment variable that overrides the default instruction set.
pub const KERNELS_ENV: &str = "WEBSLM_CPU_KERNELS";

/// An instruction set with its own kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Isa {
    /// Portable Rust, the reference every other set reproduces.
    Scalar,
    /// aarch64 Advanced SIMD (always present on aarch64).
    Neon,
    /// NEON with the `dotprod` extension (`sdot`).
    NeonDotprod,
    /// NEON with `dotprod` and `i8mm` (`smmla`, used for prefill).
    NeonI8mm,
    /// x86_64 AVX2 with FMA (and F16C, which every AVX2 CPU has).
    Avx2,
    /// AVX2 with FMA and AVX-VNNI (`vpdpbusd` on 256-bit vectors).
    AvxVnni,
    /// AVX2 with FMA and AVX-512 VNNI (`vpdpbusd`, 256-bit forms via VL).
    Avx512Vnni,
    /// WebAssembly SIMD128.
    Simd128,
    /// WebAssembly SIMD128 with relaxed SIMD (`relaxed_dot`, `relaxed_madd`).
    RelaxedSimd,
}

impl Isa {
    /// Every instruction set, from the most portable to the fastest within
    /// each architecture.
    pub const ALL: [Self; 9] = [
        Self::Scalar,
        Self::Neon,
        Self::NeonDotprod,
        Self::NeonI8mm,
        Self::Avx2,
        Self::AvxVnni,
        Self::Avx512Vnni,
        Self::Simd128,
        Self::RelaxedSimd,
    ];

    /// Stable lowercase name, as accepted by [`FromStr`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::NeonDotprod => "neon-dotprod",
            Self::NeonI8mm => "neon-i8mm",
            Self::Avx2 => "avx2",
            Self::AvxVnni => "avx-vnni",
            Self::Avx512Vnni => "avx512-vnni",
            Self::Simd128 => "simd128",
            Self::RelaxedSimd => "relaxed-simd",
        }
    }

    /// Whether this CPU (natively) or this build (wasm32) can run the
    /// kernels of this set.
    pub fn is_supported(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => true,
            #[cfg(target_arch = "aarch64")]
            Self::NeonDotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "aarch64")]
            Self::NeonI8mm => {
                std::arch::is_aarch64_feature_detected!("dotprod")
                    && std::arch::is_aarch64_feature_detected!("i8mm")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                    && std::arch::is_x86_feature_detected!("f16c")
            }
            #[cfg(target_arch = "x86_64")]
            Self::AvxVnni => {
                Self::Avx2.is_supported() && std::arch::is_x86_feature_detected!("avxvnni")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => {
                Self::Avx2.is_supported()
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::Simd128 => true,
            #[cfg(all(
                target_arch = "wasm32",
                target_feature = "simd128",
                target_feature = "relaxed-simd"
            ))]
            Self::RelaxedSimd => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// The instruction sets this CPU or build supports, scalar first.
    pub fn available() -> Vec<Self> {
        Self::ALL.into_iter().filter(|i| i.is_supported()).collect()
    }

    /// The fastest supported instruction set (detected once).
    pub fn detect() -> Self {
        static BEST: OnceLock<Isa> = OnceLock::new();
        *BEST.get_or_init(|| {
            let ranked = [
                Self::NeonI8mm,
                Self::NeonDotprod,
                Self::Neon,
                Self::Avx512Vnni,
                Self::AvxVnni,
                Self::Avx2,
                Self::RelaxedSimd,
                Self::Simd128,
            ];
            ranked
                .into_iter()
                .find(|i| i.is_supported())
                .unwrap_or(Self::Scalar)
        })
    }

    /// The default instruction set: `WEBSLM_CPU_KERNELS` when set (natively),
    /// otherwise [`Isa::detect`].
    ///
    /// # Panics
    ///
    /// If `WEBSLM_CPU_KERNELS` names an unknown or unsupported set: a test
    /// run asking for specific kernels must not silently run others.
    pub fn default_for_process() -> Self {
        static DEFAULT: OnceLock<Isa> = OnceLock::new();
        *DEFAULT.get_or_init(|| match std::env::var(KERNELS_ENV) {
            Ok(name) if !name.is_empty() => {
                let isa: Self = name
                    .parse()
                    .unwrap_or_else(|e| panic!("{KERNELS_ENV}={name}: {e}"));
                assert!(
                    isa.is_supported(),
                    "{KERNELS_ENV}={name}: not supported by this CPU or build"
                );
                isa
            }
            _ => Self::detect(),
        })
    }
}

impl fmt::Display for Isa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Isa {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|i| i.name() == s)
            .ok_or_else(|| {
                let names: Vec<_> = Self::ALL.iter().map(|i| i.name()).collect();
                format!(
                    "unknown kernel set `{s}` (expected one of {})",
                    names.join(", ")
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for isa in Isa::ALL {
            assert_eq!(isa.name().parse::<Isa>().unwrap(), isa);
        }
        assert!("sse9".parse::<Isa>().is_err());
    }

    #[test]
    fn detection_is_consistent() {
        assert!(Isa::Scalar.is_supported());
        assert!(Isa::detect().is_supported());
        assert_eq!(Isa::available()[0], Isa::Scalar);
        assert!(Isa::available().contains(&Isa::detect()));
        #[cfg(target_arch = "aarch64")]
        assert!(Isa::Neon.is_supported());
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        assert!(Isa::Simd128.is_supported());
        #[cfg(not(target_arch = "x86_64"))]
        assert!(!Isa::Avx2.is_supported());
    }
}
