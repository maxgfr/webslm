//! Inputs shared by the fixture and the benchmark. `random_hops` is copied
//! in `../tests/turn.rs`: both sides must read the same hops.

/// Channels of one hop: 40 log10 mel values, f0, voicing, energy.
pub const CHANNELS: usize = 43;

/// `n` hops of pseudo-random features (xorshift64 from `seed`): mel and
/// energy values in `[-9, 0)`, f0 and voicing in `[0, 1)`. Every value is
/// a 24-bit integer scaled exactly, so both sides compute the same floats.
pub fn random_hops(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut out = Vec::with_capacity(n * CHANNELS);
    for _ in 0..n {
        for c in 0..CHANNELS {
            let u = next();
            out.push(if c == 40 || c == 41 { u } else { -9.0 + 9.0 * u });
        }
    }
    out
}

/// The hops of sky-infer's own benchmark signal (`turn-bench.mjs`,
/// `sky-turn --bench`): 4.5 s of synthetic speech, seed 1, amplitude 1.
pub fn speech_hops() -> (Vec<f32>, usize) {
    let pcm = sky_infer::audio::synth_speech(4.5, 1, 1.0);
    sky_infer::audio::TurnFrontEnd::new().hops(&pcm, 0)
}
