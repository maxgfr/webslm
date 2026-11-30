// Rotary position embedding, "rotate half" (neox) layout, partial rotary.
// `table` holds cos and sin per row and frequency, computed on the host
// exactly like the CPU backend (f32 angle, f64 sin/cos, rounded to f32) so
// both backends rotate by the same values even at large positions: row r
// has `half` cosines then `half` sines.

struct Params {
    rows: u32,
    cols: u32,
    head_dim: u32,
    half: u32,  // rotary_dim / 2
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= P.rows * P.cols) {
        return;
    }
    let row = idx / P.cols;
    let i = (idx % P.cols) % P.head_dim;
    let rotary = 2u * P.half;
    if (i >= rotary) {
        y[idx] = x[idx];
        return;
    }
    let f = i % P.half;
    let c = table[row * rotary + f];
    let s = table[row * rotary + P.half + f];
    if (i < P.half) {
        y[idx] = x[idx] * c - x[idx + P.half] * s;
    } else {
        y[idx] = x[idx] * c + x[idx - P.half] * s;
    }
}
