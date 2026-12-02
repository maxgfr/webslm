// Group norm, pass 3 of 3: y = (x - mean) * inv * w + b per value, then a
// SiLU when `silu` is set.

struct Params {
    n: u32,
    channels: u32,
    size: u32,
    silu: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm: array<f32>;
@group(0) @binding(2) var<storage, read> wt: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.n) {
        return;
    }
    let c = i % P.channels;
    let g = c / P.size;
    var v = (x[i] - norm[2u * g]) * norm[2u * g + 1u] * wt[c] + bias[c];
    if (P.silu == 1u) {
        v = v / (1.0 + exp(-v));
    }
    y[i] = v;
}
