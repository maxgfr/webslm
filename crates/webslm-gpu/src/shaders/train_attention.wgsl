// Causal attention of a batch of equally long sequences stacked by rows
// (`TrainBackend::causal_attention`): one thread per (row, head) walks the
// keys of its sequence up to itself with an online softmax, writing the
// output and the log-sum-exp of the scaled scores (kept for the backward
// pass, which recomputes the attention weights from it).

struct Params {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    seq_len: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<storage, read_write> lse: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const HD: u32 = {{HD}}u;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 64u;
    if (idx >= P.rows * P.heads) {
        return;
    }
    let i = idx / P.heads;
    let h = idx % P.heads;
    let g = h / (P.heads / P.kv_heads);
    let qc = P.heads * HD;
    let kc = P.kv_heads * HD;
    let qb = i * qc + h * HD;
    var qv: array<f32, HD>;
    var acc: array<f32, HD>;
    for (var e = 0u; e < HD; e++) {
        qv[e] = q[qb + e];
        acc[e] = 0.0;
    }
    let start = i - i % P.seq_len;
    var m = -3.0e38;
    var l = 0.0;
    for (var j = start; j <= i; j++) {
        let kb = j * kc + g * HD;
        var s = 0.0;
        for (var e = 0u; e < HD; e++) {
            s += qv[e] * k[kb + e];
        }
        s *= P.scale;
        let mn = max(m, s);
        let corr = exp(m - mn);
        let p = exp(s - mn);
        l = l * corr + p;
        for (var e = 0u; e < HD; e++) {
            acc[e] = acc[e] * corr + p * v[kb + e];
        }
        m = mn;
    }
    for (var e = 0u; e < HD; e++) {
        o[qb + e] = acc[e] / l;
    }
    lse[i * P.heads + h] = m + log(l);
}
