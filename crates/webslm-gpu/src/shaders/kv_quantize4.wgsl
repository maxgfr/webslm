// Quantizes groups of 32 positions of a KV cache into an int4 page
// (`webslm_ops::KvDtype::Int4`), in the order of
// `webslm_ops::reference::u4_quantize_group`. Workgroup (g, kv) handles
// group g (positions first + 32 g ..) of KV head kv. Needs `kv_rotate.wgsl`.
//
// Page layout, in 32-bit words, for `page_rows` positions (R) of `width`
// channels (w: `kv_heads` heads of `head_dim`, in `head_dim / group`
// groups of channels each):
// - key codes, `[R, w]` 4-bit codes, channel c of position p at bits
//   `4 (n % 8)` of word `n / 8`, `n = p w + c`;
// - value codes, the same;
// - key scales: per position, head and group of channels, the f16 minimum
//   and step (`pack2x16float(min, step)`);
// - value scales, the same;
// - key means: per group of 32 positions, the rotated f16 mean of each
//   channel, two channels per word.
// A value is stored as `clamp(floor((x - min) / step + 0.5), 0, 15)` and
// read as `min + code · step` (plus the mean, for keys), rotated.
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
    group: u32,       // channels per scale
    block: u32,       // channels per Hadamard block
    scale: f32,       // 1 / sqrt(block)
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> ring_k: array<f32>;
@group(0) @binding(1) var<storage, read> ring_v: array<f32>;
@group(0) @binding(2) var<storage, read> in_k: array<f32>;
@group(0) @binding(3) var<storage, read> in_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> page: array<u32>;
@group(0) @binding(5) var<uniform> P: Params;

const GROUP: u32 = 32u;
const BIG: f32 = 3.0e38;

var<workgroup> mean: array<f32, 256>;
var<workgroup> group_min: array<f32, 32>;
var<workgroup> group_inv: array<f32, 32>;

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

// Quantizes the row held in `rot` (rotated, and smoothed for keys) of
// position `local` (in the page), head `kv`: its scales at `scales`, its
// codes at `codes` (word offsets of the sections).
fn quantize_row(tid: u32, local: u32, kv: u32, scales: u32, codes: u32) {
    let d = P.head_dim;
    let g = P.group;
    let groups = d / g;
    if (tid < groups) {
        var lo = BIG;
        var hi = -BIG;
        for (var i = 0u; i < g; i++) {
            let x = rot[tid * g + i];
            lo = min(lo, x);
            hi = max(hi, x);
        }
        // 1 / 15 rounded to f32, as the reference multiplies by it.
        let packed = pack2x16float(vec2<f32>(lo, (hi - lo) * bitcast<f32>(0x3d888889u)));
        let ms = unpack2x16float(packed);
        var inv = 0.0;
        if (ms.y > 0.0) {
            inv = 1.0 / ms.y;
        }
        group_min[tid] = ms.x;
        group_inv[tid] = inv;
        page[scales + (local * P.kv_heads + kv) * groups + tid] = packed;
    }
    workgroupBarrier();
    for (var wi = tid; wi < d / 8u; wi += 64u) {
        var word = 0u;
        for (var e = 0u; e < 8u; e++) {
            let c = wi * 8u + e;
            let gi = c / g;
            let q = clamp(floor((rot[c] - group_min[gi]) * group_inv[gi] + 0.5), 0.0, 15.0);
            word |= u32(q) << (4u * e);
        }
        page[codes + (local * P.width + kv * d) / 8u + wi] = word;
    }
    workgroupBarrier();
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let kv = wg.y;
    let d = P.head_dim;
    let w = P.width;
    let rows = P.page_rows;
    let groups = d / P.group;
    let p0 = P.first + wg.x * GROUP;
    let local0 = p0 - P.page_start;
    let value_codes = rows * w / 8u;
    let key_scales = rows * w / 4u;
    let value_scales = key_scales + rows * P.kv_heads * groups;
    let key_means = value_scales + rows * P.kv_heads * groups;

    // The keys' mean, summed in position order, rotated, rounded to f16.
    for (var c = tid; c < d; c += 64u) {
        var s = 0.0;
        for (var r = 0u; r < GROUP; r++) {
            s += source(false, p0 + r, kv * d + c);
        }
        rot[c] = s * (1.0 / 32.0);
    }
    rot_forward(tid, d, P.block, P.scale);
    for (var i = tid; i < d / 2u; i += 64u) {
        let packed = pack2x16float(vec2<f32>(rot[2u * i], rot[2u * i + 1u]));
        page[key_means + ((local0 / GROUP) * w + kv * d) / 2u + i] = packed;
        let m = unpack2x16float(packed);
        mean[2u * i] = m.x;
        mean[2u * i + 1u] = m.y;
    }
    workgroupBarrier();

    // Keys: rotated, minus the mean.
    for (var r = 0u; r < GROUP; r++) {
        for (var c = tid; c < d; c += 64u) {
            rot[c] = source(false, p0 + r, kv * d + c);
        }
        rot_forward(tid, d, P.block, P.scale);
        for (var c = tid; c < d; c += 64u) {
            rot[c] = rot[c] - mean[c];
        }
        workgroupBarrier();
        quantize_row(tid, local0 + r, kv, key_scales, 0u);
    }
    // Values: rotated.
    for (var r = 0u; r < GROUP; r++) {
        for (var c = tid; c < d; c += 64u) {
            rot[c] = source(true, p0 + r, kv * d + c);
        }
        rot_forward(tid, d, P.block, P.scale);
        quantize_row(tid, local0 + r, kv, value_scales, value_codes);
    }
}
