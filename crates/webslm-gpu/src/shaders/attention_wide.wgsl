// Attention for heads wider than `attention.wgsl` holds (its queries live
// in a 256-value workgroup array): the full VAE's middle attention has a
// single head of 512 channels. Workgroup (chunk, head, query) walks the
// keys in blocks of 64 with an online softmax, like `attention.wgsl`, and
// writes output values `chunk * 256 ..< chunk * 256 + 256` of its head.
// Each block's scores are dot products over the whole head, accumulated 256
// values of the query at a time (the query chunk goes through workgroup
// memory), so every head size works; workgroups of the other chunks of the
// same head recompute the same scores.
// Queries are `[queries, heads * d]`, keys and values `[keys, kv_heads *
// d]` (query head h reads key/value head h / (heads / kv_heads)). With
// `window > 0`, query row i only sees key rows within `window` of it
// (`|i - j| <= window`); with `causal > 0` only the keys up to `i + causal -
// 1`; with `softcap > 0` the scaled scores become `softcap * tanh(score /
// softcap)`.

struct Params {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    keys: u32,
    window: u32,      // 0: every key
    scale: f32,
    causal: u32,      // 0: bidirectional, else 1 + the first query's position
    softcap: f32,     // 0: no cap
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = 64u;
const CHUNK: u32 = 256u;
const NEG: f32 = -1.0e30;

var<workgroup> qs: array<f32, CHUNK>;
var<workgroup> p: array<f32, WG>;
var<workgroup> red: array<f32, WG>;

fn reduce_max(tid: u32, x: f32) -> f32 {
    red[tid] = x;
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

fn reduce_sum(tid: u32, x: f32) -> f32 {
    red[tid] = x;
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
    let chunk = wg.x;
    let head = wg.y;
    let i = wg.z;
    let d = P.head_dim;
    let width = P.heads * d;
    let kv_width = P.kv_heads * d;
    var lo = 0u;
    var hi = P.keys;
    if (P.window > 0u) {
        if (i > P.window) {
            lo = i - P.window;
        }
        // The host caps the window, so `i + window + 1` does not overflow.
        hi = min(hi, i + P.window + 1u);
    }
    if (P.causal > 0u) {
        hi = min(hi, i + P.causal);
    }
    let qbase = i * width + head * d;
    let col = (head / (P.heads / P.kv_heads)) * d;
    let first = chunk * CHUNK;

    var m = NEG;
    var l = 0.0;
    var acc = vec4<f32>(0.0);
    for (var base = lo; base < hi; base += WG) {
        let j = base + tid;
        var s = 0.0;
        for (var c0 = 0u; c0 < d; c0 += CHUNK) {
            let len = min(CHUNK, d - c0);
            for (var t = tid; t < len; t += WG) {
                qs[t] = q[qbase + c0 + t];
            }
            workgroupBarrier();
            if (j < hi) {
                let kb = j * kv_width + col + c0;
                for (var t = 0u; t < len; t++) {
                    s += qs[t] * k[kb + t];
                }
            }
            workgroupBarrier();
        }
        var score = NEG;
        if (j < hi) {
            score = s * P.scale;
            if (P.softcap > 0.0) {
                score = P.softcap * tanh(clamp(score / P.softcap, -15.0, 15.0));
            }
        }
        let new_m = max(m, reduce_max(tid, score));
        var e = 0.0;
        if (j < hi) {
            e = exp(score - new_m);
        }
        p[tid] = e;
        let block_sum = reduce_sum(tid, e);
        let corr = exp(m - new_m);
        l = l * corr + block_sum;
        let n = min(WG, hi - base);
        var add = vec4<f32>(0.0);
        for (var jj = 0u; jj < n; jj++) {
            let vb = (base + jj) * kv_width + col + first;
            let pj = p[jj];
            for (var c = 0u; c < 4u; c++) {
                let t = tid + c * WG;
                if (first + t < d) {
                    add[c] += pj * v[vb + t];
                }
            }
        }
        acc = acc * corr + add;
        m = new_m;
        workgroupBarrier();
    }

    // No visible key (a query row past the keys' band): zeros.
    let inv = select(0.0, 1.0 / l, l > 0.0);
    for (var c = 0u; c < 4u; c++) {
        let t = tid + c * WG;
        if (first + t < d) {
            out[qbase + first + t] = acc[c] * inv;
        }
    }
}
