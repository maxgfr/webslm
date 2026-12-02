// Quantizes groups of 32 positions of a KV cache into an int8 page (the
// KIVI layout of `webslm_ops::KvDtype::Int8`). Workgroup (g, kv) handles
// group g (positions first + 32 g ..) of KV head kv.
//
// Page layout, in 32-bit words, for `page_rows` positions of `width`
// channels (`kv_heads` heads of `head_dim`):
// - key codes, `[page_rows, width]` bytes;
// - value codes, `[page_rows, width]` bytes;
// - key scales: `(min, step)` per group of 32 positions and channel;
// - value scales: `(min, step)` per position and head.
// A value is stored as `clamp(floor((x - min) · 255 / range + 0.5), 0,
// 255)` and read as `min + code · range / 255`.
//
// Positions below `split` come from the f32 ring (`ring_k`, `ring_v`,
// position p in row p % slots), the others from the appended rows (`in_k`,
// `in_v`, position p in row p - split).

struct Params {
    width: u32,
    kv_heads: u32,
    head_dim: u32,
    slots: u32,
    split: u32,
    first: u32,       // first position quantized (a multiple of 32)
    page_start: u32,
    page_rows: u32,
}

@group(0) @binding(0) var<storage, read> ring_k: array<f32>;
@group(0) @binding(1) var<storage, read> ring_v: array<f32>;
@group(0) @binding(2) var<storage, read> in_k: array<f32>;
@group(0) @binding(3) var<storage, read> in_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> page: array<u32>;
@group(0) @binding(5) var<uniform> P: Params;

const GROUP: u32 = 32u;
const BIG: f32 = 3.0e38;

fn source(values: bool, p: u32, c: u32) -> f32 {
    if (p < P.split) {
        let at = (p % P.slots) * P.width + c;
        if (values) {
            return ring_v[at];
        }
        return ring_k[at];
    }
    let at = (p - P.split) * P.width + c;
    if (values) {
        return in_v[at];
    }
    return in_k[at];
}

fn code(x: f32, lo: f32, inv: f32) -> u32 {
    return u32(clamp(floor((x - lo) * inv + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let kv = wg.y;
    let d = P.head_dim;
    let w = P.width;
    let p0 = P.first + wg.x * GROUP;
    let local0 = p0 - P.page_start;
    let key_scales = P.page_rows * w / 2u;
    let value_codes = P.page_rows * w / 4u;
    let value_scales = key_scales + (P.page_rows / GROUP) * w * 2u;

    // Keys, per channel over the group: four channels per thread, so that
    // each thread writes whole words.
    for (var c4 = tid; c4 < d / 4u; c4 += 64u) {
        let c = kv * d + c4 * 4u;
        var lo = vec4<f32>(BIG);
        var hi = vec4<f32>(-BIG);
        for (var r = 0u; r < GROUP; r++) {
            for (var e = 0u; e < 4u; e++) {
                let x = source(false, p0 + r, c + e);
                lo[e] = min(lo[e], x);
                hi[e] = max(hi[e], x);
            }
        }
        var inv = vec4<f32>(0.0);
        for (var e = 0u; e < 4u; e++) {
            let range = hi[e] - lo[e];
            if (range > 0.0) {
                inv[e] = 255.0 / range;
            }
            let s = key_scales + ((local0 / GROUP) * w + c + e) * 2u;
            page[s] = bitcast<u32>(lo[e]);
            page[s + 1u] = bitcast<u32>(range / 255.0);
        }
        for (var r = 0u; r < GROUP; r++) {
            var word = 0u;
            for (var e = 0u; e < 4u; e++) {
                word |= code(source(false, p0 + r, c + e), lo[e], inv[e]) << (8u * e);
            }
            page[((local0 + r) * w + c) / 4u] = word;
        }
    }

    // Values, per position and head: one position per thread.
    if (tid < GROUP) {
        let p = p0 + tid;
        let local = local0 + tid;
        var lo = BIG;
        var hi = -BIG;
        for (var t = 0u; t < d; t++) {
            let x = source(true, p, kv * d + t);
            lo = min(lo, x);
            hi = max(hi, x);
        }
        let range = hi - lo;
        var inv = 0.0;
        if (range > 0.0) {
            inv = 255.0 / range;
        }
        let s = value_scales + (local * P.kv_heads + kv) * 2u;
        page[s] = bitcast<u32>(lo);
        page[s + 1u] = bitcast<u32>(range / 255.0);
        for (var t = 0u; t < d; t += 4u) {
            var word = 0u;
            for (var e = 0u; e < 4u; e++) {
                word |= code(source(true, p, kv * d + t + e), lo, inv) << (8u * e);
            }
            page[value_codes + (local * w + kv * d + t) / 4u] = word;
        }
    }
}
