// A decode position's attention from its projection, in one dispatch:
// `attention_inputs.wgsl` (optional RMSNorm of each head, RoPE, the key and
// value written to the cache) followed by `attention_decode.wgsl` (one
// query over a short cache), with the same arithmetic as the two kernels.
// One workgroup of 256 threads per query head.
//
// Every workgroup prepares its query head and the key and value heads of
// its group in workgroup memory: threads 0..63 the query, 64..127 the key
// (the 64-thread reduction of `attention_inputs.wgsl`), 128..255 load the
// value. The first query head of each group writes the key and value to
// cache row `row`; the attention reads the new position from workgroup
// memory and every earlier one from the cache, so no workgroup reads what
// another one writes in this dispatch.
//
// `qkv` is the fused projection `[q | k | v]` of the position.

struct Params {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pos: u32,         // position of the query (the new one)
    window: u32,      // 0: no sliding window
    slots: u32,       // ring buffer size, 0: position j in row j
    scale: f32,
    row: u32,         // cache row of position `pos`
    half: u32,        // rotary_dim / 2
    norm: u32,        // 1: RMSNorm each head first
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> q_norm: array<f32>;
@group(0) @binding(2) var<storage, read> k_norm: array<f32>;
@group(0) @binding(3) var<storage, read> table: array<f32>;
@group(0) @binding(4) var<storage, read_write> keys: array<f32>;
@group(0) @binding(5) var<storage, read_write> values: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(7) var<uniform> P: Params;

const WG: u32 = 256u;
// Threads preparing a query or key head (`attention_inputs.wgsl`'s
// workgroup).
const PREP: u32 = 64u;
const NEG: f32 = -1.0e30;

var<workgroup> raw_q: array<f32, WG>;
var<workgroup> raw_k: array<f32, WG>;
var<workgroup> qs: array<f32, WG>;
var<workgroup> kn: array<f32, WG>;
var<workgroup> vn: array<f32, WG>;
var<workgroup> red_q: array<f32, PREP>;
var<workgroup> red_k: array<f32, PREP>;
var<workgroup> p: array<f32, WG>;
var<workgroup> red: array<f32, WG>;

fn cache_row(j: u32) -> u32 {
    if (P.slots > 0u) {
        return j % P.slots;
    }
    return j;
}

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

// RoPE of value t of the normalized query (`is_q`) or key head
// (`attention_inputs.wgsl`).
fn rotate(is_q: bool, t: u32) -> f32 {
    var h = raw_k[t];
    if (is_q) {
        h = raw_q[t];
    }
    var v = h;
    if (t < 2u * P.half) {
        let f = t % P.half;
        let c = table[f];
        let s = table[P.half + f];
        if (t < P.half) {
            var o = raw_k[t + P.half];
            if (is_q) {
                o = raw_q[t + P.half];
            }
            v = h * c - o * s;
        } else {
            var o = raw_k[t - P.half];
            if (is_q) {
                o = raw_q[t - P.half];
            }
            v = h * c + o * s;
        }
    }
    return v;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let head = wg.x;
    let d = P.head_dim;
    let kv = head / (P.heads / P.kv_heads);
    let width = P.kv_heads * d;
    let k_src = P.heads * d + kv * d;
    let v_src = P.heads * d + width + kv * d;
    // Which head a thread prepares: 0 query, 1 key, 2 value.
    let role = min(tid / PREP, 2u);
    let lt = tid - role * PREP;

    if (role == 0u) {
        for (var t = lt; t < d; t += PREP) {
            raw_q[t] = qkv[head * d + t];
        }
    } else if (role == 1u) {
        for (var t = lt; t < d; t += PREP) {
            raw_k[t] = qkv[k_src + t];
        }
    } else {
        for (var t = lt; t < d; t += WG - 2u * PREP) {
            vn[t] = qkv[v_src + t];
        }
    }
    workgroupBarrier();
    if (P.norm == 1u) {
        var s = 0.0;
        if (role == 0u) {
            for (var t = lt; t < d; t += PREP) {
                s += raw_q[t] * raw_q[t];
            }
            red_q[lt] = s;
        } else if (role == 1u) {
            for (var t = lt; t < d; t += PREP) {
                s += raw_k[t] * raw_k[t];
            }
            red_k[lt] = s;
        }
        workgroupBarrier();
        for (var stride = PREP / 2u; stride > 0u; stride /= 2u) {
            if (role == 0u && lt < stride) {
                red_q[lt] += red_q[lt + stride];
            } else if (role == 1u && lt < stride) {
                red_k[lt] += red_k[lt + stride];
            }
            workgroupBarrier();
        }
        let inv_q = 1.0 / sqrt(red_q[0] / f32(d) + P.eps);
        let inv_k = 1.0 / sqrt(red_k[0] / f32(d) + P.eps);
        workgroupBarrier();
        if (role == 0u) {
            for (var t = lt; t < d; t += PREP) {
                raw_q[t] = q_norm[t] * (raw_q[t] * inv_q);
            }
        } else if (role == 1u) {
            for (var t = lt; t < d; t += PREP) {
                raw_k[t] = k_norm[t] * (raw_k[t] * inv_k);
            }
        }
        workgroupBarrier();
    }
    if (role == 0u) {
        for (var t = lt; t < d; t += PREP) {
            qs[t] = rotate(true, t);
        }
    } else if (role == 1u) {
        for (var t = lt; t < d; t += PREP) {
            kn[t] = rotate(false, t);
        }
    }
    workgroupBarrier();
    // The first query head of the group stores the new key and value.
    if (head % (P.heads / P.kv_heads) == 0u && tid < d) {
        keys[P.row * width + kv * d + tid] = kn[tid];
        values[P.row * width + kv * d + tid] = vn[tid];
    }

    // `attention_decode.wgsl`, reading position `pos` from `kn` and `vn`.
    var lo = 0u;
    if (P.window > 0u && P.pos + 1u > P.window) {
        lo = P.pos + 1u - P.window;
    }
    // The host only uses this kernel when `d` divides 256.
    let groups = WG / d;
    let c = tid % d;
    let g = tid / d;
    var m = NEG;
    var l = 0.0;
    var acc = 0.0;
    for (var base = lo; base <= P.pos; base += WG) {
        let j = base + tid;
        var score = NEG;
        if (j < P.pos) {
            let kb = cache_row(j) * width + kv * d;
            var s = 0.0;
            for (var t = 0u; t < d; t++) {
                s += qs[t] * keys[kb + t];
            }
            score = s * P.scale;
        } else if (j == P.pos) {
            var s = 0.0;
            for (var t = 0u; t < d; t++) {
                s += qs[t] * kn[t];
            }
            score = s * P.scale;
        }
        let new_m = max(m, reduce_max(tid, score));
        var e = 0.0;
        if (j <= P.pos) {
            e = exp(score - new_m);
        }
        p[tid] = e;
        let block_sum = reduce_sum(tid, e);
        let corr = exp(m - new_m);
        l = l * corr + block_sum;
        let n = min(WG, P.pos + 1u - base);
        var add = 0.0;
        for (var jj = g; jj < n; jj += groups) {
            let jx = base + jj;
            var value = vn[c];
            if (jx < P.pos) {
                value = values[cache_row(jx) * width + kv * d + c];
            }
            add += p[jj] * value;
        }
        acc = acc * corr + add;
        m = new_m;
        workgroupBarrier();
    }
    red[tid] = acc;
    workgroupBarrier();
    if (g == 0u) {
        var s = 0.0;
        for (var k = 0u; k < groups; k++) {
            s += red[k * d + c];
        }
        y[head * d + c] = s / l;
    }
}
