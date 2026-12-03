// Backward pass of causal attention, keys and values: one thread per (row
// j, kv head g) sums over the query heads of its group and the rows i >= j
// of its sequence: dV_j = Σ P_ij dO_i and dK_j = scale · Σ P_ij (dO_i · v_j
// - D_i) q_i, with P recomputed from the log-sum-exp and D from the query
// pass.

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
@group(0) @binding(3) var<storage, read> lse: array<f32>;
@group(0) @binding(4) var<storage, read> d_o: array<f32>;
@group(0) @binding(5) var<storage, read> dd: array<f32>;
@group(0) @binding(6) var<storage, read_write> dk: array<f32>;
@group(0) @binding(7) var<storage, read_write> dv: array<f32>;
@group(0) @binding(8) var<uniform> P: Params;

const HD: u32 = {{HD}}u;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 64u;
    if (idx >= P.rows * P.kv_heads) {
        return;
    }
    let j = idx / P.kv_heads;
    let g = idx % P.kv_heads;
    let group = P.heads / P.kv_heads;
    let qc = P.heads * HD;
    let kc = P.kv_heads * HD;
    let kb = j * kc + g * HD;
    var kv: array<f32, HD>;
    var vv: array<f32, HD>;
    var ak: array<f32, HD>;
    var av: array<f32, HD>;
    for (var e = 0u; e < HD; e++) {
        kv[e] = k[kb + e];
        vv[e] = v[kb + e];
        ak[e] = 0.0;
        av[e] = 0.0;
    }
    let end = j - j % P.seq_len + P.seq_len;
    for (var hh = 0u; hh < group; hh++) {
        let h = g * group + hh;
        for (var i = j; i < end; i++) {
            let qb = i * qc + h * HD;
            var s = 0.0;
            var dp = 0.0;
            for (var e = 0u; e < HD; e++) {
                s += q[qb + e] * kv[e];
                dp += d_o[qb + e] * vv[e];
            }
            let p = exp(s * P.scale - lse[i * P.heads + h]);
            let ds = p * (dp - dd[i * P.heads + h]) * P.scale;
            for (var e = 0u; e < HD; e++) {
                av[e] += p * d_o[qb + e];
                ak[e] += ds * q[qb + e];
            }
        }
    }
    for (var e = 0u; e < HD; e++) {
        dk[kb + e] = ak[e];
        dv[kb + e] = av[e];
    }
}
