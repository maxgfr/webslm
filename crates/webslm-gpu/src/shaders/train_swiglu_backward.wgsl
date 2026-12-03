// Gradients of silu(gate) · up: dgate = dy · up · σ(g) (1 + g (1 - σ(g))),
// dup = dy · silu(g).

struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dgate: array<f32>;
@group(0) @binding(4) var<storage, read_write> dup: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.n) {
        return;
    }
    let g = gate[i];
    let d = dy[i];
    let s = 1.0 / (1.0 + exp(-g));
    dup[i] = d * g * s;
    dgate[i] = d * up[i] * s * (1.0 + g * (1.0 - s));
}
