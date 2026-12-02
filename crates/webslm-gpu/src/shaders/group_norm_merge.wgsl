// Group norm, pass 2 of 3: one thread per group merges the partial
// statistics of its splits (Chan et al.'s parallel variance) and writes
// the group's mean and `1 / sqrt(var + eps)`.

struct Params {
    groups: u32,
    splits: u32,
    eps: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> stats: array<f32>;
@group(0) @binding(1) var<storage, read_write> norm: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= P.groups) {
        return;
    }
    var n = 0.0;
    var mean = 0.0;
    var m2 = 0.0;
    for (var s = 0u; s < P.splits; s++) {
        let o = (g * P.splits + s) * 3u;
        let nb = stats[o];
        let total = n + nb;
        let d = stats[o + 1u] - mean;
        mean += d * nb / total;
        m2 += stats[o + 2u] + d * d * n * nb / total;
        n = total;
    }
    norm[2u * g] = mean;
    norm[2u * g + 1u] = 1.0 / sqrt(m2 / n + P.eps);
}
