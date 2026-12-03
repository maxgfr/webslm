// Attention inputs of a few positions (a speculative verification pass) in
// one dispatch. Workgroup (h, r) handles head h of row r, a query head for
// h < heads and key head h - heads otherwise: optional RMSNorm of the head,
// then RoPE from the host's cos/sin table (per row, `half` cosines then
// `half` sines). Rotated queries go to `q_out` (`[m, heads * head_dim]`);
// rotated keys, and the values, go straight into the f32 KV cache at row
// `row0 + r` (modulo `slots` in a ring buffer). The same arithmetic as
// `attention_inputs.wgsl` per head.
//
// `src` holds the queries `[m, heads * head_dim]` from element 0, the keys
// and the values `[m, kv_heads * head_dim]` from `k_off` and `v_off` (the
// pieces of the split projection, in one buffer).

struct Params {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    half: u32,       // rotary_dim / 2
    row0: u32,       // cache row of the first position (keys)
    slots: u32,      // ring slots, 0 for a page
    norm: u32,       // 1: RMSNorm each head first
    eps: f32,
    k_off: u32,
    v_off: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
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
    let h = wg.x - select(P.heads, 0u, is_q);
    let r = wg.y;
    var width = P.kv_heads * d;
    var src0 = P.k_off + r * width + h * d;
    if (is_q) {
        width = P.heads * d;
        src0 = r * width + h * d;
    }
    for (var t = tid; t < d; t += WG) {
        head[t] = src[src0 + t];
    }
    workgroupBarrier();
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
        let inv = 1.0 / sqrt(red[0] / f32(d) + P.eps);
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
    let t0 = r * rotary;
    var row = P.row0 + r;
    if (P.slots > 0u) {
        row = row % P.slots;
    }
    for (var t = tid; t < d; t += WG) {
        var v = head[t];
        if (t < rotary) {
            let f = t % P.half;
            let c = table[t0 + f];
            let s = table[t0 + P.half + f];
            if (t < P.half) {
                v = head[t] * c - head[t + P.half] * s;
            } else {
                v = head[t] * c + head[t - P.half] * s;
            }
        }
        if (is_q) {
            q_out[src0 + t] = v;
        } else {
            keys[row * width + h * d + t] = v;
            values[row * width + h * d + t] = src[P.v_off + r * width + h * d + t];
        }
    }
}
