// Output gate `y = x * sigmoid(gate)`. `gate` has one value per element of
// `x` (`groups == cols`) or one per group of `cols / groups` consecutive
// columns (per-head gates).

struct Params {
    n: u32,       // elements of x
    cols: u32,    // columns of x
    groups: u32,  // columns of gate
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.n) {
        return;
    }
    let row = i / P.cols;
    let group = (i % P.cols) / (P.cols / P.groups);
    let g = gate[row * P.groups + group];
    y[i] = x[i] * (1.0 / (1.0 + exp(-g)));
}
