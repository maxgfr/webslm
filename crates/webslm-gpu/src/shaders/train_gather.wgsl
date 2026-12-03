// Gathers rows `ids` of an f32 table: thread (col, t) copies value `col`
// of row ids[t].

struct Params {
    cols: u32,
    count: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> table: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let t = gid.y;
    if (col >= P.cols || t >= P.count) {
        return;
    }
    y[t * P.cols + col] = table[ids[t] * P.cols + col];
}
