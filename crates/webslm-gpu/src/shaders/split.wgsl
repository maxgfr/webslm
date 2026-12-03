// Splits the columns of `src` (`[rows, cols]`) into up to four pieces in
// one pass: piece p, columns `start[p] .. start[p] + width[p]`, is written
// `[rows, width[p]]` from element `dst_off[p]` of `dst` (each piece at an
// offset the device can bind, so that it can be used as a tensor of its
// own). One thread per element of `src`.

struct Params {
    rows: u32,
    cols: u32,
    pieces: u32,
    _pad: u32,
    start: vec4<u32>,
    width: vec4<u32>,
    dst_off: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.rows * P.cols) {
        return;
    }
    let row = i / P.cols;
    let col = i % P.cols;
    for (var p = 0u; p < P.pieces; p++) {
        if (col >= P.start[p] && col < P.start[p] + P.width[p]) {
            dst[P.dst_off[p] + row * P.width[p] + col - P.start[p]] = src[i];
        }
    }
}
