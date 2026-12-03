// The states of linear attention: for head h, entry (a, b) of `S` (`[d, d +
// 1]`, the last column the key sum `z`) is `Σ_j k[j][a] v[j][b]` (`Σ_j
// k[j][a]` for b = d), over every key row in order. One thread per entry.

struct Params {
    heads: u32,
    head_dim: u32,
    keys: u32,
    total: u32,       // heads * d * (d + 1)
}

@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= P.total) {
        return;
    }
    let d = P.head_dim;
    let entries = d * (d + 1u);
    let head = idx / entries;
    let e = idx % entries;
    let a = e / (d + 1u);
    let b = e % (d + 1u);
    let width = P.heads * d;
    let kc = head * d + a;
    var acc = 0.0;
    if (b < d) {
        let vc = head * d + b;
        for (var j = 0u; j < P.keys; j++) {
            acc += k[j * width + kc] * v[j * width + vc];
        }
    } else {
        for (var j = 0u; j < P.keys; j++) {
            acc += k[j * width + kc];
        }
    }
    state[idx] = acc;
}
