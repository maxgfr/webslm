// Reads chosen positions of one segment of a KV cache (see
// `kv_attention.wgsl` for the segments) into an f32 tensor: output row i of
// head kv is the key (or value) at position `positions[kv * n + i]`, when
// that position lies in `lo..hi`. Workgroup (i, kv). Used to evict
// positions, to rewind a quantized cache into its quantized part, and to
// score keys. Int4 values are rotated back (`kv_rotate.wgsl`, prepended).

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
    group: u32,       // int4: channels per scale
    block: u32,       // int4: channels per Hadamard block
    rot_scale: f32,   // int4: 1 / sqrt(block)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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

// Channel t of head kv of the int4 key (or rotated value) at position j.
fn load4(j: u32, kv: u32, t: u32) -> f32 {
    let d = P.head_dim;
    let w = P.kv_heads * d;
    let local = j - P.page_start;
    let key_scales = P.page_rows * w / 4u;
    let n = local * w + kv * d + t;
    if (P.values == 0u) {
        let code = (src[n / 8u] >> ((n % 8u) * 4u)) & 0xfu;
        let ms = unpack2x16float(src[key_scales + (local / GROUP) * w + kv * d + t]);
        return ms.x + f32(code) * ms.y;
    }
    let groups = d / P.group;
    let scales = key_scales + (P.page_rows / GROUP) * w;
    let code = (src[P.page_rows * w / 8u + n / 8u] >> ((n % 8u) * 4u)) & 0xfu;
    let ms = unpack2x16float(src[scales + (local * P.kv_heads + kv) * groups + t / P.group]);
    return ms.x + f32(code) * ms.y;
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = wg.x;
    let kv = wg.y;
    let j = positions[kv * P.n + i];
    let held = j >= P.lo && j < P.hi;
    let d = P.head_dim;
    let w = P.kv_heads * d;
    // Rotated int4 values: the whole workgroup rotates them back (uniform
    // control flow around the barriers).
    if (P.mode == 3u && P.values != 0u) {
        for (var t = tid; t < d; t += 64u) {
            var x = 0.0;
            if (held) {
                x = load4(j, kv, t);
            }
            rot[t] = x;
        }
        rot_inverse(tid, d, P.block, P.rot_scale);
        if (held) {
            for (var t = tid; t < d; t += 64u) {
                out[i * w + kv * d + t] = rot[t];
            }
        }
        return;
    }
    if (!held) {
        return;
    }
    for (var t = tid; t < d; t += 64u) {
        if (P.mode == 3u) {
            out[i * w + kv * d + t] = load4(j, kv, t);
        } else {
            out[i * w + kv * d + t] = load_at(j, kv * d + t);
        }
    }
}
