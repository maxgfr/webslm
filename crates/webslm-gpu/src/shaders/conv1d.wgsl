// Depthwise causal conv1d with a rolling history (LFM2 short convolution).
// y[t, c] = bias[c] + Σ_j w[c, j] · ext[t + j, c], where `ext` is the
// history (`kernel - 1` rows, oldest first) followed by x. The new history
// is written by `conv_shift.wgsl`. Gated (LFM2): the input is `b ⊙ x` and
// the output `c ⊙ conv`.

struct Params {
    m: u32,         // rows of x
    channels: u32,
    kernel: u32,
    has_bias: u32,
    gated: u32,     // 1: the input is b ⊙ x and the output c ⊙ conv
    _pad0: u32,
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
@group(0) @binding(7) var<uniform> P: Params;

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
    if (idx >= P.m * P.channels) {
        return;
    }
    let t = idx / P.channels;
    let c = idx % P.channels;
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
