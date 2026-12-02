// LayerNorm of each row: `y = (x - mean) / sqrt(var + eps) * w + b`, one
// workgroup per row. The mean, then the biased variance of the centered
// values, are reduced in workgroup memory (two passes over the row, like
// `rms_norm.wgsl`).

struct Params {
    cols: u32,
    rows: u32,
    eps: f32,
    has_bias: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = 256u;
var<workgroup> part: array<f32, WG>;

fn reduce(tid: u32, v: f32) -> f32 {
    part[tid] = v;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            part[tid] += part[tid + stride];
        }
        workgroupBarrier();
    }
    let r = part[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    // `row` is uniform: every thread of a workgroup takes the same branch.
    let valid = row < P.rows;
    let base = row * P.cols;
    var s = 0.0;
    if (valid) {
        for (var i = tid; i < P.cols; i += WG) {
            s += x[base + i];
        }
    }
    let mean = reduce(tid, s) / f32(P.cols);
    var sq = 0.0;
    if (valid) {
        for (var i = tid; i < P.cols; i += WG) {
            let c = x[base + i] - mean;
            sq += c * c;
        }
    }
    let inv = 1.0 / sqrt(reduce(tid, sq) / f32(P.cols) + P.eps);
    if (valid) {
        for (var i = tid; i < P.cols; i += WG) {
            var b = 0.0;
            if (P.has_bias == 1u) {
                b = bias[i];
            }
            y[base + i] = (x[base + i] - mean) * inv * wt[i] + b;
        }
    }
}
