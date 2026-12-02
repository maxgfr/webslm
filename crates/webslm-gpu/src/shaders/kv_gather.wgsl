// Reads chosen positions of one segment of a KV cache (see
// `kv_attention.wgsl` for the segments) into an f32 tensor: output row i of
// head kv is the key (or value) at position `positions[kv * n + i]`, when
// that position lies in `lo..hi`. Workgroup (i, kv). Used to evict
// positions, to rewind an int8 cache into its quantized part, and to score
// keys.

struct Params {
    kv_heads: u32,
    head_dim: u32,
    n: u32,
    lo: u32,
    hi: u32,
    page_start: u32,
    slots: u32,
    page_rows: u32,
    mode: u32,
    values: u32,      // 1: values, 0: keys
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

const GROUP: u32 = 32u;

fn load_at(j: u32, c: u32) -> f32 {
    let w = P.kv_heads * P.head_dim;
    if (P.mode == 1u) {
        return bitcast<f32>(src[(j % P.slots) * w + c]);
    }
    let local = j - P.page_start;
    if (P.mode == 0u) {
        return bitcast<f32>(src[local * w + c]);
    }
    let key_scales = P.page_rows * w / 2u;
    if (P.values == 0u) {
        let byte = local * w + c;
        let code = (src[byte / 4u] >> ((byte % 4u) * 8u)) & 0xffu;
        let s = key_scales + ((local / GROUP) * w + c) * 2u;
        return bitcast<f32>(src[s]) + f32(code) * bitcast<f32>(src[s + 1u]);
    }
    let byte = P.page_rows * w + local * w + c;
    let code = (src[byte / 4u] >> ((byte % 4u) * 8u)) & 0xffu;
    let s = key_scales + (P.page_rows / GROUP) * w * 2u
        + (local * P.kv_heads + c / P.head_dim) * 2u;
    return bitcast<f32>(src[s]) + f32(code) * bitcast<f32>(src[s + 1u]);
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = wg.x;
    let kv = wg.y;
    let j = positions[kv * P.n + i];
    if (j < P.lo || j >= P.hi) {
        return;
    }
    let d = P.head_dim;
    let w = P.kv_heads * d;
    for (var t = tid; t < d; t += 64u) {
        out[i * w + kv * d + t] = load_at(j, kv * d + t);
    }
}
