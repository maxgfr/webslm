// Gradient of the input of an RMSNorm over groups of d values: with
// inv = 1 / sqrt(mean(x²) + eps) and g = w ⊙ dy,
// dx = inv · g - x · inv³ · Σ(g ⊙ x) / d. One workgroup per group.

struct Params {
    d: u32,
    groups: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = {{WG}}u;
var<workgroup> ss: array<f32, WG>;
var<workgroup> sd: array<f32, WG>;

@compute @workgroup_size(WG)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let group = wg.x + wg.y * nwg.x;
    if (group >= P.groups) {
        return;
    }
    let base = group * P.d;
    var sq = 0.0;
    var dot = 0.0;
    for (var i = tid; i < P.d; i += WG) {
        let v = x[base + i];
        sq += v * v;
        dot += v * dy[base + i] * w[i];
    }
    ss[tid] = sq;
    sd[tid] = dot;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            ss[tid] += ss[tid + s];
            sd[tid] += sd[tid + s];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(ss[0] / f32(P.d) + P.eps);
    let c = inv * inv * inv * sd[0] / f32(P.d);
    for (var i = tid; i < P.d; i += WG) {
        dx[base + i] = inv * (dy[base + i] * w[i]) - x[base + i] * c;
    }
}
