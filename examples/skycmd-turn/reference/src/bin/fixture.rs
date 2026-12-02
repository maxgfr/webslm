//! Writes `turn_reference.json` (sky-infer's decisions on pseudo-random
//! hops and on its benchmark signal) and `speech_hops.f32` (that signal's
//! hops, little-endian f32) into the given directory.
//!
//! Usage: `fixture <s6-ear2-nano.gguf> <out-dir>`

use std::fmt::Write as _;
use std::path::PathBuf;

use sky_infer::TernaryCompute;
use sky_infer::turn::TurnModel;
use skycmd_turn_reference::{CHANNELS, random_hops, speech_hops};

/// `(name, hops, seed)`: windows of one position, of a position and a
/// remainder, partial, exact and longer than `window_hops` (400).
const CASES: [(&str, usize, u64); 8] = [
    ("one-position", 8, 1),
    ("remainder", 13, 2),
    ("short", 57, 3),
    ("half", 200, 4),
    ("almost-full", 399, 5),
    ("full", 400, 6),
    ("longer", 640, 7),
    ("full-other-seed", 400, 8),
];

fn floats(v: &[f32]) -> String {
    let items: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
    format!("[{}]", items.join(", "))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, gguf, out] = &args[..] else {
        eprintln!("usage: fixture <s6-ear2-nano.gguf> <out-dir>");
        std::process::exit(2);
    };
    let bytes = std::fs::read(gguf).expect("read the GGUF file");
    let mut model = TurnModel::from_bytes(&bytes).expect("load");
    // What TurnDetector does: ternary matrices dequantized to f32 panels.
    model.prepare_compute(TernaryCompute::Auto);
    let out = PathBuf::from(out);

    let (speech, speech_n) = speech_hops();
    let le: Vec<u8> = speech.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out.join("speech_hops.f32"), le).expect("write speech_hops.f32");

    let mut cases = Vec::new();
    let mut inputs: Vec<(String, usize, Option<u64>, Vec<f32>)> = CASES
        .iter()
        .map(|&(name, n, seed)| (name.to_owned(), n, Some(seed), random_hops(n, seed)))
        .collect();
    inputs.push(("speech".to_owned(), speech_n, None, speech));
    for (name, n, seed, hops) in &inputs {
        assert_eq!(hops.len(), n * CHANNELS);
        let decision = model.decide_hops(hops, *n).expect("decide");
        let keep = (*n).min(model.cfg.window_hops);
        let tail = &hops[(n - keep) * CHANNELS..n * CHANNELS];
        let (x, t) = sky_infer::audio::normalize_window(tail, keep, model.cfg.hops_per_position);
        let (_, pooled) = model.encode(&x, t).expect("encode");
        let mut case = String::new();
        write!(
            case,
            "{{\"name\": \"{name}\", \"hops\": {n}, \"seed\": {}, \"positions\": {}, \
             \"logit\": {:?}, \"prob\": {:?}, \"pooled\": {}}}",
            seed.map_or("null".to_owned(), |s| s.to_string()),
            decision.positions,
            decision.logit,
            decision.prob,
            floats(&pooled)
        )
        .unwrap();
        eprintln!("{name}: {n} hops, {} positions, prob {}", decision.positions, decision.prob);
        cases.push(case);
    }
    let json = format!(
        "{{\n \"reference\": \"sky-infer at maxgfr/skycmd@57993c58e7b3da78e64f674b10ed230921cd647a, \
         TernaryCompute::Auto (f32)\",\n \"model\": \"s6-ear2-nano.gguf\",\n \
         \"temperature\": {:?},\n \"threshold_p85\": {:?},\n \"cases\": [\n  {}\n ]\n}}\n",
        model.cfg.temperature,
        model.cfg.tau85,
        cases.join(",\n  ")
    );
    std::fs::write(out.join("turn_reference.json"), json).expect("write turn_reference.json");
}
