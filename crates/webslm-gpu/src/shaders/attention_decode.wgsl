// Decode attention (one query) over a short KV cache in one pass: one
// workgroup of 256 threads per head. Each block of 256 keys gets one score
// per thread, an online-softmax update (workgroup max and sum), then the
// weighted values: `256 / head_dim` groups of `head_dim` threads (one output
// value per thread) each sum a share of the block's keys; the groups'
// partial sums are added at the end. Replaces the split pass and its merge
// pass of `attention.wgsl` when the cache is short (one dispatch, every
// thread busy). Ring-buffer caches map position j to row j % slots.

struct Params {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pos: u32,         // position of the query (the last cached one)
    window: u32,      // 0: no sliding window
    slots: u32,       // ring buffer size, 0: position j in row j
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = 256u;
const NEG: f32 = -1.0e30;

var<workgroup> qs: array<f32, WG>;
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

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let head = wg.x;
    let d = P.head_dim;
    let kv = head / (P.heads / P.kv_heads);
    let width = P.kv_heads * d;
    var lo = 0u;
    if (P.window > 0u && P.pos + 1u > P.window) {
        lo = P.pos + 1u - P.window;
    }
    if (tid < d) {
        qs[tid] = q[head * d + tid];
    }
    workgroupBarrier();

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
        if (j <= P.pos) {
            let kb = cache_row(j) * width + kv * d;
            var s = 0.0;
            for (var t = 0u; t < d; t++) {
                s += qs[t] * keys[kb + t];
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
            add += p[jj] * values[cache_row(base + jj) * width + kv * d + c];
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
