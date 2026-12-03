// Depthwise causal conv1d with a rolling history (LFM2 short convolution,
// Qwen3.5's DeltaNet convolution), and the update of that history, in one
// dispatch.
// y[t, c] = bias[c] + Σ_j w[c, j] · ext[t + j, c], where `ext` is the
// history (`kernel - 1` rows, oldest first) followed by x. Gated (LFM2): the
// input is `b ⊙ x` and the output `c ⊙ conv`.
//
// Thread (t, c) computes y[t, c] when t < m, and row t of the new history
// (the last `kernel - 1` rows of `ext`) when t < kernel - 1. The new
// history goes to another buffer than the one read (the state swaps the
// two), so no thread overwrites a value another one still reads.

struct Params {
    m: u32,         // rows of x
    channels: u32,
    kernel: u32,
    has_bias: u32,
    gated: u32,     // 1: the input is b ⊙ x and the output c ⊙ conv
    rows: u32,      // max(m, kernel - 1): rows of the thread grid
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read> wt: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> gate_b: array<f32>;
@group(0) @binding(6) var<storage, read> gate_c: array<f32>;
@group(0) @binding(7) var<storage, read_write> new_hist: array<f32>;
@group(0) @binding(8) var<uniform> P: Params;

fn ext(row: u32, c: u32) -> f32 {
    let past = P.kernel - 1u;
    if (row < past) {
        return hist[row * P.channels + c];
    }
    let i = (row - past) * P.channels + c;
    if (P.gated == 1u) {
        return gate_b[i] * x[i];
    }
    return x[i];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= P.rows * P.channels) {
        return;
    }
    let t = idx / P.channels;
    let c = idx % P.channels;
    if (t < P.m) {
        var acc = 0.0;
        if (P.has_bias == 1u) {
            acc = bias[c];
        }
        for (var j = 0u; j < P.kernel; j++) {
            acc += wt[c * P.kernel + j] * ext(t + j, c);
        }
        if (P.gated == 1u) {
            acc = gate_c[idx] * acc;
        }
        y[idx] = acc;
    }
    if (t + 1u < P.kernel) {
        new_hist[idx] = ext(P.m + t, c);
    }
}
