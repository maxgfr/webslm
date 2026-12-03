// The outputs of linear attention: `out[i][h][b] = (q_i · S_h[:, b]) / (q_i
// · z_h + eps)`, with the states of `linear_attention_state.wgsl`. One
// thread per output value.

struct Params {
    heads: u32,
    head_dim: u32,
    total: u32,       // queries * heads * d
    eps: f32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= P.total) {
        return;
    }
    let d = P.head_dim;
    let b = idx % d;
    let t = idx / d;
    let head = t % P.heads;
    let i = t / P.heads;
    let qb = (i * P.heads + head) * d;
    let sb = head * d * (d + 1u);
    var num = 0.0;
    var den = 0.0;
    for (var a = 0u; a < d; a++) {
        let qa = q[qb + a];
        num += qa * state[sb + a * (d + 1u) + b];
        den += qa * state[sb + a * (d + 1u) + d];
    }
    out[idx] = num / (den + P.eps);
}
