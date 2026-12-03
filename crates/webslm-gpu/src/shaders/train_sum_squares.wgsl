// Σ x² over n values, in two passes: pass 0 sums strided runs of x into
// one partial sum per workgroup (`partial`), pass 1 (a single workgroup)
// adds the partial sums into y[0].

struct Params {
    n: u32,
    pass_: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    var s = 0.0;
    if (P.pass_ == 0u) {
        let stride = nwg.x * 256u;
        for (var i = wg.x * 256u + tid; i < P.n; i += stride) {
            let v = x[i];
            s += v * v;
        }
    } else {
        for (var i = tid; i < P.n; i += 256u) {
            s += x[i];
        }
    }
    part[tid] = s;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w >>= 1u) {
        if (tid < w) {
            part[tid] += part[tid + w];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        y[wg.x] = part[0];
    }
}
