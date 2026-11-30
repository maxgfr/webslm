// Element-wise binary ops: `a + b`, `a * b` and SwiGLU `silu(a) * b`.
// `b` either has `a`'s shape or is a single row broadcast over the rows of
// `a` (`b_cols` > 0).

struct Params {
    n: u32,       // elements
    b_cols: u32,  // 0: same shape; otherwise broadcast row width
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

fn apply(x: f32, z: f32) -> f32 {
    {{OP}}
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.n) {
        return;
    }
    var j = i;
    if (P.b_cols > 0u) {
        j = i % P.b_cols;
    }
    y[i] = apply(a[i], b[j]);
}
