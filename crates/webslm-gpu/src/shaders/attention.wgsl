// Causal grouped-query attention over a KV cache, split along the keys
// ("flash decoding"): workgroup (split, head, query) computes, for the keys
// of its split that the query may see, the running maximum `m`, the sum
// `l` of `exp(score - m)` and the unnormalized output `Σ exp(score - m) v`,
// walking the keys in blocks of 64 with an online softmax. A second pass
// (`attention_reduce.wgsl`) merges the splits. Decode uses many splits to
// spread one query over the GPU; prefill and short decode contexts use a
// single split, which writes the normalized output directly (no second
// pass).
// Ring-buffer caches (sliding-window layers) map position j to row
// j % slots. With `all_keys > 0` the attention is bidirectional (vision
// and text encoders): every query sees keys `0..all_keys`, read from a
// `[all_keys, width]` tensor instead of a cache, or with `window > 0` the
// keys within `window - 1` positions of it on either side. With `softcap >
// 0` the scaled scores are soft-capped (Gemma 2) before the softmax.
// After ggml's WebGPU `flash_attn_vec_split.wgsl` / `_reduce.wgsl`, MIT.

struct Params {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    window: u32,      // 0: no sliding window
    splits: u32,
    keys_per_split: u32,
    scale: f32,
    direct: u32,      // 1: a single split, write the normalized output
    slots: u32,       // ring buffer size, 0: position j in row j
    all_keys: u32,    // > 0: bidirectional over this many keys
    softcap: f32,     // > 0: scores become softcap * tanh(score / softcap)
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = 64u;
const MAX_DIM: u32 = 256u;
const NEG: f32 = -1.0e30;

// The cache row of position j (a ring buffer holds it in row j % slots).
fn cache_row(j: u32) -> u32 {
    if (P.slots > 0u) {
        return j % P.slots;
    }
    return j;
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
    let width = P.kv_heads * d;
    let pos = P.start_pos + i;
    var lo = 0u;
    if (P.window > 0u && pos + 1u > P.window) {
        lo = pos + 1u - P.window;
    }
    let s0 = max(split * P.keys_per_split, lo);
    var end = pos + 1u;
    if (P.all_keys > 0u) {
        end = P.all_keys;
        // A band of `window - 1` keys on each side (text encoders' local
        // attention): keys `pos + 1 - window ..= pos + window - 1`.
        if (P.window > 0u) {
            end = min(end, pos + P.window);
        }
    }
    let s1 = min((split + 1u) * P.keys_per_split, end);

    let qbase = (i * P.heads + head) * d;
    for (var t = tid; t < d; t += WG) {
        qs[t] = q[qbase + t];
    }
    workgroupBarrier();

    var m = NEG;
    var l = 0.0;
    var acc = vec4<f32>(0.0);
    for (var base = s0; base < s1; base += WG) {
        let j = base + tid;
        var score = NEG;
        if (j < s1) {
            let kb = cache_row(j) * width + kv * d;
            var s = 0.0;
            for (var t = 0u; t < d; t++) {
                s += qs[t] * keys[kb + t];
            }
            score = s * P.scale;
            if (P.softcap > 0.0) {
                score = P.softcap * tanh(clamp(score / P.softcap, -15.0, 15.0));
            }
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
            let vb = cache_row(base + jj) * width + kv * d;
            let pj = p[jj];
            for (var c = 0u; c < 4u; c++) {
                let t = tid + c * WG;
                if (t < d) {
                    add[c] += pj * values[vb + t];
                }
            }
        }
        acc = acc * corr + add;
        m = new_m;
        workgroupBarrier();
    }

    if (P.direct == 1u) {
        // One split: `partial` is the output, `[queries, heads * d]`.
        let inv = 1.0 / l;
        for (var c = 0u; c < 4u; c++) {
            let t = tid + c * WG;
            if (t < d) {
                partial[(i * P.heads + head) * d + t] = acc[c] * inv;
            }
        }
        return;
    }
    // Partial result of this split: m, l, then d accumulated values.
    let out = ((i * P.heads + head) * P.splits + split) * (d + 2u);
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
