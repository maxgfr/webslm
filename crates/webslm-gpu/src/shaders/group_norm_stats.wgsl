// Group norm, pass 1 of 3: per (split, group) workgroup, the count, mean
// and sum of squared deviations (M2) of the group's values over a band of
// `per_split` pixels, two passes over the band. Images are channels last:
// `[pixels, channels]`, group `g` the channels `g * size .. (g + 1) * size`.

struct Params {
    pixels: u32,
    channels: u32,
    size: u32,       // channels per group
    per_split: u32,  // pixels per split
    splits: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> stats: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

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

fn at(p0: u32, g: u32, i: u32) -> f32 {
    let p = p0 + i / P.size;
    let c = g * P.size + i % P.size;
    return x[p * P.channels + c];
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let split = wg.x;
    let g = wg.y;
    let p0 = split * P.per_split;
    let p1 = min(p0 + P.per_split, P.pixels);
    let n = (p1 - p0) * P.size;
    var s = 0.0;
    for (var i = tid; i < n; i += WG) {
        s += at(p0, g, i);
    }
    let mean = reduce(tid, s) / f32(n);
    var q = 0.0;
    for (var i = tid; i < n; i += WG) {
        let d = at(p0, g, i) - mean;
        q += d * d;
    }
    let m2 = reduce(tid, q);
    if (tid == 0u) {
        let o = (g * P.splits + split) * 3u;
        stats[o] = f32(n);
        stats[o + 1u] = mean;
        stats[o + 2u] = m2;
    }
}
