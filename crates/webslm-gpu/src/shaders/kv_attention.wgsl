// Causal grouped-query attention over one segment of a paged or int8 KV
// cache: the keys of positions `lo..hi` held in one buffer, split along the
// keys like `attention.wgsl`. Workgroup (split, head, query) writes the
// running maximum, the sum of exponentials and the unnormalized output of
// its keys to `partial`, at split `split_base + split` of `splits`;
// `attention_reduce.wgsl` merges every split of every segment.
//
// Segments (`mode`):
// 0. f32 page: position j in row j - page_start of `kbuf` / `vbuf`;
// 1. f32 ring: position j in row j % slots;
// 2. int8 page (KIVI layout, see `kv_quantize.wgsl`), bound to both `kbuf`
//    and `vbuf`: position j at j - page_start, read back as
//    `min + code · step`;
// 3. int4 page (see `kv_quantize4.wgsl`), bound to both: keys and values
//    are rotated, so the workgroup rotates its query first and its sum of
//    values back at the end (`kv_rotate.wgsl`, prepended).
// f32 values are read as the bits of `array<u32>`.

struct Params {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    start_pos: u32,   // cache row of the first query
    window: u32,      // 0: no sliding window
    splits: u32,      // splits of every segment together
    keys_per_split: u32,
    scale: f32,
    split_base: u32,  // first split of this segment
    lo: u32,          // positions of this segment: lo..hi
    hi: u32,
    page_start: u32,
    slots: u32,
    page_rows: u32,   // positions a quantized page holds
    mode: u32,
    group: u32,       // int4: channels per scale
    block: u32,       // int4: channels per Hadamard block
    rot_scale: f32,   // int4: 1 / sqrt(block)
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kbuf: array<u32>;
@group(0) @binding(2) var<storage, read> vbuf: array<u32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = 64u;
const MAX_DIM: u32 = 256u;
const NEG: f32 = -1.0e30;
const GROUP: u32 = 32u;

fn f32_index(j: u32, c: u32) -> u32 {
    let w = P.kv_heads * P.head_dim;
    if (P.mode == 1u) {
        return (j % P.slots) * w + c;
    }
    return (j - P.page_start) * w + c;
}

// Channel c of the key at position j.
fn key_at(j: u32, c: u32) -> f32 {
    if (P.mode != 2u) {
        return bitcast<f32>(kbuf[f32_index(j, c)]);
    }
    let w = P.kv_heads * P.head_dim;
    let local = j - P.page_start;
    let byte = local * w + c;
    let code = (kbuf[byte / 4u] >> ((byte % 4u) * 8u)) & 0xffu;
    let s = P.page_rows * w / 2u + ((local / GROUP) * w + c) * 2u;
    return bitcast<f32>(kbuf[s]) + f32(code) * bitcast<f32>(kbuf[s + 1u]);
}

// Channel c of the value at position j.
fn value_at(j: u32, c: u32) -> f32 {
    if (P.mode != 2u) {
        return bitcast<f32>(vbuf[f32_index(j, c)]);
    }
    let w = P.kv_heads * P.head_dim;
    let local = j - P.page_start;
    let byte = P.page_rows * w + local * w + c;
    let code = (vbuf[byte / 4u] >> ((byte % 4u) * 8u)) & 0xffu;
    let s = P.page_rows * w / 2u + (P.page_rows / GROUP) * w * 2u
        + (local * P.kv_heads + c / P.head_dim) * 2u;
    return bitcast<f32>(vbuf[s]) + f32(code) * bitcast<f32>(vbuf[s + 1u]);
}

// Int4 page sections (word offsets, see `kv_quantize4.wgsl`).
fn int4_key_scales() -> u32 {
    return P.page_rows * P.kv_heads * P.head_dim / 4u;
}

fn int4_value_scales() -> u32 {
    return int4_key_scales() + P.page_rows * P.kv_heads * (P.head_dim / P.group);
}

fn int4_key_means() -> u32 {
    return int4_value_scales() + P.page_rows * P.kv_heads * (P.head_dim / P.group);
}

// Score of the int4 key at position j (head kv) with the rotated query, in
// channel order: `qs[t] · (min + code · step + mean)`.
fn int4_score(j: u32, kv: u32) -> f32 {
    let d = P.head_dim;
    let w = P.kv_heads * d;
    let local = j - P.page_start;
    let codes = (local * w + kv * d) / 8u;
    let scales = int4_key_scales() + (local * P.kv_heads + kv) * (d / P.group);
    let means = int4_key_means() + ((local / GROUP) * w + kv * d) / 2u;
    var s = 0.0;
    for (var wi = 0u; wi < d / 8u; wi++) {
        let word = kbuf[codes + wi];
        let ms = unpack2x16float(kbuf[scales + wi * 8u / P.group]);
        for (var e = 0u; e < 8u; e += 2u) {
            let t = wi * 8u + e;
            let mean = unpack2x16float(kbuf[means + t / 2u]);
            s += qs[t] * (ms.x + f32((word >> (4u * e)) & 0xfu) * ms.y + mean.x);
            s += qs[t + 1u] * (ms.x + f32((word >> (4u * e + 4u)) & 0xfu) * ms.y + mean.y);
        }
    }
    return s;
}

// Channel t of the int4 value at position j (head kv), rotated.
fn int4_value(j: u32, kv: u32, t: u32) -> f32 {
    let d = P.head_dim;
    let local = j - P.page_start;
    let n = local * P.kv_heads * d + kv * d + t;
    let code = (vbuf[P.page_rows * P.kv_heads * d / 8u + n / 8u] >> ((n % 8u) * 4u)) & 0xfu;
    let ms = unpack2x16float(vbuf[int4_value_scales() + (local * P.kv_heads + kv) * (d / P.group) + t / P.group]);
    return ms.x + f32(code) * ms.y;
}

var<workgroup> qs: array<f32, MAX_DIM>;
var<workgroup> p: array<f32, WG>;
var<workgroup> red: array<f32, WG>;

fn reduce_max(tid: u32, v: f32) -> f32 {
    red[tid] = v;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            red[tid] = max(red[tid], red[tid + stride]);
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn reduce_sum(tid: u32, v: f32) -> f32 {
    red[tid] = v;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let split = wg.x;
    let head = wg.y;
    let i = wg.z;
    let d = P.head_dim;
    let kv = head / (P.heads / P.kv_heads);
    let pos = P.start_pos + i;
    var lo = P.lo + split * P.keys_per_split;
    if (P.window > 0u && pos + 1u > P.window) {
        lo = max(lo, pos + 1u - P.window);
    }
    let s0 = lo;
    let s1 = min(min(P.lo + (split + 1u) * P.keys_per_split, P.hi), pos + 1u);

    let qbase = (i * P.heads + head) * d;
    for (var t = tid; t < d; t += WG) {
        qs[t] = q[qbase + t];
    }
    workgroupBarrier();
    let int4 = P.mode == 3u;
    if (int4) {
        for (var t = tid; t < d; t += WG) {
            rot[t] = qs[t];
        }
        rot_forward(tid, d, P.block, P.rot_scale);
        for (var t = tid; t < d; t += WG) {
            qs[t] = rot[t];
        }
        workgroupBarrier();
    }

    var m = NEG;
    var l = 0.0;
    var acc = vec4<f32>(0.0);
    for (var base = s0; base < s1; base += WG) {
        let j = base + tid;
        var score = NEG;
        if (j < s1) {
            var s = 0.0;
            if (int4) {
                s = int4_score(j, kv);
            } else {
                for (var t = 0u; t < d; t++) {
                    s += qs[t] * key_at(j, kv * d + t);
                }
            }
            score = s * P.scale;
        }
        let new_m = max(m, reduce_max(tid, score));
        var e = 0.0;
        if (j < s1) {
            e = exp(score - new_m);
        }
        p[tid] = e;
        let block_sum = reduce_sum(tid, e);
        let corr = exp(m - new_m);
        l = l * corr + block_sum;
        let n = min(WG, s1 - base);
        var add = vec4<f32>(0.0);
        for (var jj = 0u; jj < n; jj++) {
            let pj = p[jj];
            for (var c = 0u; c < 4u; c++) {
                let t = tid + c * WG;
                if (t < d) {
                    if (int4) {
                        add[c] += pj * int4_value(base + jj, kv, t);
                    } else {
                        add[c] += pj * value_at(base + jj, kv * d + t);
                    }
                }
            }
        }
        acc = acc * corr + add;
        m = new_m;
        workgroupBarrier();
    }

    // An int4 segment's sum of values is rotated: rotate it back (the
    // merge of the splits is linear).
    if (int4) {
        workgroupBarrier();
        for (var c = 0u; c < 4u; c++) {
            let t = tid + c * WG;
            if (t < d) {
                rot[t] = acc[c];
            }
        }
        rot_inverse(tid, d, P.block, P.rot_scale);
        for (var c = 0u; c < 4u; c++) {
            let t = tid + c * WG;
            if (t < d) {
                acc[c] = rot[t];
            }
        }
    }

    let out = ((i * P.heads + head) * P.splits + P.split_base + split) * (d + 2u);
    if (tid == 0u) {
        partial[out] = m;
        partial[out + 1u] = l;
    }
    for (var c = 0u; c < 4u; c++) {
        let t = tid + c * WG;
        if (t < d) {
            partial[out + 2u + t] = acc[c];
        }
    }
}
