// Merges the per-split partial results of `attention.wgsl`:
// `out = Σ_s exp(m_s - M) acc_s / Σ_s exp(m_s - M) l_s` with `M = max_s m_s`.
// One workgroup per (head, query).

struct Params {
    heads: u32,
    head_dim: u32,
    splits: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> partial: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let head = wg.x;
    let i = wg.y;
    let d = P.head_dim;
    let base = (i * P.heads + head) * P.splits * (d + 2u);
    var mx = -1.0e30;
    for (var s = 0u; s < P.splits; s++) {
        let o = base + s * (d + 2u);
        if (partial[o + 1u] > 0.0) {
            mx = max(mx, partial[o]);
        }
    }
    var total = 0.0;
    for (var s = 0u; s < P.splits; s++) {
        let o = base + s * (d + 2u);
        let l = partial[o + 1u];
        if (l > 0.0) {
            total += l * exp(partial[o] - mx);
        }
    }
    let inv = 1.0 / total;
    for (var t = tid; t < d; t += 64u) {
        var acc = 0.0;
        for (var s = 0u; s < P.splits; s++) {
            let o = base + s * (d + 2u);
            if (partial[o + 1u] > 0.0) {
                acc += partial[o + 2u + t] * exp(partial[o] - mx);
            }
        }
        y[(i * P.heads + head) * d + t] = acc * inv;
    }
}
