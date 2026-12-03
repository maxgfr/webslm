// RMSNorm over groups of `d` consecutive values (whole rows, or one head):
// `y = x / sqrt(mean(x²) + eps) * (w + offset)`, one workgroup per group.
// The sum of squares is accumulated in f32 per thread and reduced in
// workgroup memory (after ggml's WebGPU `rms_norm_mul.wgsl`, MIT).
//
// Fused variants, each saving the dispatch of an element-wise op on the
// result: RESIDUAL adds it to `other` (`other + norm(x)`, a sandwich norm
// before its residual connection, LFM3); GATE multiplies it by the SiLU of
// `other` (`silu(other) * norm(x)`, the gated norm of Qwen3.5's DeltaNet
// output), with the expressions of the separate `add` and `swiglu` kernels.

struct Params {
    d: u32,
    groups: u32,
    eps: f32,
    offset: f32, // 1.0 for Gemma-style `1 + w`, 0.0 otherwise
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> other: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = {{WG}}u;
const RESIDUAL: bool = {{RESIDUAL}};
const GATE: bool = {{GATE}};
var<workgroup> part: array<f32, WG>;

@compute @workgroup_size({{WG}})
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let g = wg.x + wg.y * nwg.x;
    // `g` is uniform: every thread of a workgroup takes the same branch.
    let valid = g < P.groups;
    let base = g * P.d;
    var s = 0.0;
    if (valid) {
        for (var i = tid; i < P.d; i += WG) {
            let v = x[base + i];
            s += v * v;
        }
    }
    part[tid] = s;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            part[tid] += part[tid + stride];
        }
        workgroupBarrier();
    }
    if (valid) {
        let inv = 1.0 / sqrt(part[0] / f32(P.d) + P.eps);
        for (var i = tid; i < P.d; i += WG) {
            var v = (wt[i] + P.offset) * (x[base + i] * inv);
            if (RESIDUAL) {
                v = other[base + i] + v;
            }
            if (GATE) {
                let z = other[base + i];
                v = z / (1.0 + exp(-z)) * v;
            }
            y[base + i] = v;
        }
    }
}
