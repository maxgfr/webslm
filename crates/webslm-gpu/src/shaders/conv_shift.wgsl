// New history of a causal convolution: the last `kernel - 1` rows of
// `[history; x]` (see `conv1d.wgsl`).

struct Params {
    m: u32,         // rows of x
    channels: u32,
    kernel: u32,
    gated: u32,     // 1: inputs are b ⊙ x
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> gate_b: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    let past = P.kernel - 1u;
    if (idx >= past * P.channels) {
        return;
    }
    let row = P.m + idx / P.channels;
    let c = idx % P.channels;
    if (row < past) {
        y[idx] = hist[row * P.channels + c];
    } else {
        let i = (row - past) * P.channels + c;
        if (P.gated == 1u) {
            y[idx] = gate_b[i] * x[i];
        } else {
            y[idx] = x[i];
        }
    }
}
