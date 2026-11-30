// Attention inputs of one decode position, in one dispatch: for every
// query and key head, optional RMSNorm of the head, then RoPE from the
// host's cos/sin table; rotated queries go to `q_out`, rotated keys and the
// values straight into the KV cache at row `row`. Workgroup h < heads
// handles query head h, the others key/value head h - heads.
//
// `qkv` is the fused projection `[q | k | v]` of the position.

struct Params {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    half: u32,      // rotary_dim / 2
    row: u32,       // cache row written (the position, or its ring slot)
    norm: u32,      // 1: RMSNorm each head first
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> q_norm: array<f32>;
@group(0) @binding(2) var<storage, read> k_norm: array<f32>;
@group(0) @binding(3) var<storage, read> table: array<f32>;
@group(0) @binding(4) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> keys: array<f32>;
@group(0) @binding(6) var<storage, read_write> values: array<f32>;
@group(0) @binding(7) var<uniform> P: Params;

const WG: u32 = 64u;
var<workgroup> head: array<f32, 256>;
var<workgroup> red: array<f32, WG>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let d = P.head_dim;
    let is_q = wg.x < P.heads;
    let kv = wg.x - select(P.heads, 0u, is_q);
    var src = wg.x * d;
    if (!is_q) {
        src = P.heads * d + kv * d;
    }
    for (var t = tid; t < d; t += WG) {
        head[t] = qkv[src + t];
    }
    workgroupBarrier();
    var inv = 1.0;
    if (P.norm == 1u) {
        var s = 0.0;
        for (var t = tid; t < d; t += WG) {
            s += head[t] * head[t];
        }
        red[tid] = s;
        workgroupBarrier();
        for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
            if (tid < stride) {
                red[tid] += red[tid + stride];
            }
            workgroupBarrier();
        }
        inv = 1.0 / sqrt(red[0] / f32(d) + P.eps);
        workgroupBarrier();
        for (var t = tid; t < d; t += WG) {
            var wt = k_norm[t];
            if (is_q) {
                wt = q_norm[t];
            }
            head[t] = wt * (head[t] * inv);
        }
        workgroupBarrier();
    }
    let rotary = 2u * P.half;
    let width = P.kv_heads * d;
    for (var t = tid; t < d; t += WG) {
        var v = head[t];
        if (t < rotary) {
            let f = t % P.half;
            let c = table[f];
            let s = table[P.half + f];
            if (t < P.half) {
                v = head[t] * c - head[t + P.half] * s;
            } else {
                v = head[t] * c + head[t - P.half] * s;
            }
        }
        if (is_q) {
            q_out[wg.x * d + t] = v;
        } else {
            keys[P.row * width + kv * d + t] = v;
            values[P.row * width + kv * d + t] = qkv[(P.heads + P.kv_heads) * d + kv * d + t];
        }
    }
}
