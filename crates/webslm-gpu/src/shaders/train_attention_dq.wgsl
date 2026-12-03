// Backward pass of causal attention, queries: one thread per (row i, head
// h) computes D = dO_i · O_i (written to `dd` for the key pass) and
// dQ_i = scale · Σ_j P_ij (dO_i · v_j - D) k_j over the keys of its
// sequence up to i, recomputing P_ij = exp(scale q_i · k_j - lse_i).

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
@group(0) @binding(3) var<storage, read> o: array<f32>;
@group(0) @binding(4) var<storage, read> lse: array<f32>;
@group(0) @binding(5) var<storage, read> d_o: array<f32>;
@group(0) @binding(6) var<storage, read_write> dq: array<f32>;
@group(0) @binding(7) var<storage, read_write> dd: array<f32>;
@group(0) @binding(8) var<uniform> P: Params;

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
    var dov: array<f32, HD>;
    var acc: array<f32, HD>;
    var d = 0.0;
    for (var e = 0u; e < HD; e++) {
        dov[e] = d_o[qb + e];
        d += dov[e] * o[qb + e];
        acc[e] = 0.0;
    }
    dd[i * P.heads + h] = d;
    let l = lse[i * P.heads + h];
    let start = i - i % P.seq_len;
    for (var j = start; j <= i; j++) {
        let kb = j * kc + g * HD;
        var s = 0.0;
        var dp = 0.0;
        for (var e = 0u; e < HD; e++) {
            s += q[qb + e] * k[kb + e];
            dp += dov[e] * v[kb + e];
        }
        let p = exp(s * P.scale - l);
        let ds = p * (dp - d) * P.scale;
        for (var e = 0u; e < HD; e++) {
            acc[e] += ds * k[kb + e];
        }
    }
    for (var e = 0u; e < HD; e++) {
        dq[qb + e] = acc[e];
    }
}
