// One AdamW update (torch.optim.AdamW): p ← p (1 - lr·wd), m ← β₁m + (1-β₁)g,
// v ← β₂v + (1-β₂)g², p ← p - (lr / bc1) · m / (sqrt(v) / bc2 + ε), with
// bc1 = 1 - β₁ᵗ and bc2 = sqrt(1 - β₂ᵗ).

struct Params {
    n: u32,
    decay: f32,     // 1 - lr · weight_decay
    step_size: f32, // lr / bc1
    bc2: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read> m_in: array<f32>;
@group(0) @binding(3) var<storage, read> v_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> p_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> m_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_out: array<f32>;
@group(0) @binding(7) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.n) {
        return;
    }
    let g = grad[i];
    let m = P.beta1 * m_in[i] + (1.0 - P.beta1) * g;
    let v = P.beta2 * v_in[i] + (1.0 - P.beta2) * g * g;
    let denom = sqrt(v) / P.bc2 + P.eps;
    p_out[i] = param[i] * P.decay - P.step_size * m / denom;
    m_out[i] = m;
    v_out[i] = v;
}
