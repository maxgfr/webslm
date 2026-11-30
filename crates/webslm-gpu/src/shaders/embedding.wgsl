// Gathers rows `ids` of an embedding table stored in any format: thread
// (u, t) decodes values 8u..8u + 8 of row ids[t] if that row lives in this
// chunk of the table.

struct Params {
    rows: u32,       // rows of this chunk
    k: u32,          // values per row
    units: u32,      // ceil(k / 8)
    row_words: u32,
    blocks: u32,
    scale_off: u32,
    row0: u32,       // first table row of this chunk
    count: u32,      // number of ids
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;

{{FORMAT}}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.x;
    let t = gid.y;
    if (u >= P.units || t >= P.count) {
        return;
    }
    let id = ids[t];
    if (id < P.row0 || id >= P.row0 + P.rows) {
        return;
    }
    let q = deq8(id - P.row0, u * 8u);
    let base = t * P.k + u * 8u;
    for (var e = 0u; e < 8u; e++) {
        if (u * 8u + e < P.k) {
            y[base + e] = q[e / 4u][e % 4u];
        }
    }
}
