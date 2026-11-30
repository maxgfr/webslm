// Strided 2-D copy: dst[dst_off + r * dst_stride + c] =
// src[src_off + r * src_stride + c] for r < rows, c < cols. Used for column
// and row slices, KV-cache appends and cache growth.

struct Params {
    rows: u32,
    cols: u32,
    src_stride: u32,
    src_off: u32,
    dst_stride: u32,
    dst_off: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= P.rows * P.cols) {
        return;
    }
    let r = idx / P.cols;
    let c = idx % P.cols;
    dst[P.dst_off + r * P.dst_stride + c] = src[P.src_off + r * P.src_stride + c];
}
