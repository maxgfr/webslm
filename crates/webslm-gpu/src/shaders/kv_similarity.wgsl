// KeyDiff scores: for KV head wg.x, the cosine similarity between each key
// of `keys` (`[len, kv_heads * head_dim]`) and the sum of that head's keys
// (the direction of their mean), 0 when either is zero. Output
// `[kv_heads, len]`.

struct Params {
    kv_heads: u32,
    head_dim: u32,
    len: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> keys: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

const WG: u32 = 64u;

var<workgroup> mean: array<f32, 256>;
var<workgroup> red: array<f32, WG>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let kv = wg.x;
    let d = P.head_dim;
    let w = P.kv_heads * d;
    for (var t = tid; t < d; t += WG) {
        var s = 0.0;
        for (var j = 0u; j < P.len; j++) {
            s += keys[j * w + kv * d + t];
        }
        mean[t] = s;
    }
    workgroupBarrier();
    var s2 = 0.0;
    for (var t = tid; t < d; t += WG) {
        s2 += mean[t] * mean[t];
    }
    red[tid] = s2;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        workgroupBarrier();
    }
    let mean_norm = sqrt(red[0]);
    for (var j = tid; j < P.len; j += WG) {
        var dot = 0.0;
        var norm = 0.0;
        for (var t = 0u; t < d; t++) {
            let x = keys[j * w + kv * d + t];
            dot += x * mean[t];
            norm += x * x;
        }
        let denom = sqrt(norm) * mean_norm;
        var score = 0.0;
        if (denom > 0.0) {
            score = dot / denom;
        }
        out[kv * P.len + j] = score;
    }
}
