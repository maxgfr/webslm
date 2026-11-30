// Numerically stable softmax of each row, one workgroup per row.

struct Params {
    cols: u32,
    rows: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

const WG: u32 = 256u;
var<workgroup> part: array<f32, WG>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    let valid = row < P.rows;
    let base = row * P.cols;
    var m = -3.0e38;
    if (valid) {
        for (var i = tid; i < P.cols; i += WG) {
            m = max(m, x[base + i]);
        }
    }
    part[tid] = m;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            part[tid] = max(part[tid], part[tid + stride]);
        }
        workgroupBarrier();
    }
    let mx = part[0];
    workgroupBarrier();
    var s = 0.0;
    if (valid) {
        for (var i = tid; i < P.cols; i += WG) {
            let e = exp(x[base + i] - mx);
            y[base + i] = e;
            s += e;
        }
    }
    part[tid] = s;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            part[tid] += part[tid + stride];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / part[0];
    if (valid) {
        // Each thread rescales the values it wrote itself.
        for (var i = tid; i < P.cols; i += WG) {
            y[base + i] *= inv;
        }
    }
}
