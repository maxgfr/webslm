// y = x · Wᵀ for a single activation row (decode), weights in any format,
// optionally fused with the RMSNorm of x before it and a residual add
// after it.
//
// One workgroup computes ROWS = 16 consecutive output rows, a group of 32
// threads per pair of rows (fewer reduction steps and more work per thread
// than 64, which suits the short rows of small models). Threads stride
// over the row in units of 8 values: each loads 8 activations once,
// decodes the matching 8 weights of its two rows in registers (`deq8`) and
// accumulates in f32; partial sums are then reduced in workgroup memory.
// Structure after ggml's WebGPU `mul_mat_vec.wgsl` (workgroup reduction
// variant), MIT, see THIRD_PARTY.md.
//
// With GLU, the activations are `silu(gate) * up` of two inputs (the
// SwiGLU of a feed-forward block, fused into its down projection).
//
// With NORM, every workgroup first computes the RMS of x itself (x is a
// few KB, read from cache) and scales the activations as it loads them:
// `x / rms * (norm + offset)`, the same as a separate RMSNorm.
//
// With GATE, the activations are `x * sigmoid(g)` (an attention output
// gate fused into the output projection, the expression of `gate.wgsl`),
// `g` from `norm`: one value per `P.group` consecutive activations.
//
// TODO: a subgroup reduction (`subgroupAdd`) would replace the tree below,
// but wgpu 30 only exposes subgroups natively, not on the web.

struct Params {
    rows: u32,       // rows of this weight chunk
    k: u32,          // values per row (activation width)
    units: u32,      // ceil(k / 8)
    row_words: u32,
    blocks: u32,     // blocks (or super-blocks) per row
    scale_off: u32,
    y_off: u32,      // first output column of this chunk
    _pad: u32,
    eps: f32,        // NORM: epsilon
    offset: f32,     // NORM: 1.0 for `x * (1 + w)`, 0.0 otherwise
    _pad1: u32,
    group: u32,      // GATE: activations per gate value
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> norm: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const WG: u32 = 256u;
const ROWS: u32 = 16u;
// Threads per output row.
const TPR: u32 = 32u;
const NORM: bool = {{NORM}};
// SwiGLU input: x holds the gate and `norm` the up projection; the
// activations are `silu(gate) * up`.
const GLU: bool = {{GLU}};
const RESIDUAL: bool = {{RESIDUAL}};
const GATE: bool = {{GATE}};

var<workgroup> part: array<f32, 512>;

fn load_x(v: u32, inv: f32) -> vec4<f32> {
    var out = vec4<f32>(0.0);
    if (GATE) {
        for (var i = 0u; i < 4u; i++) {
            if (v + i < P.k) {
                out[i] = x[v + i] * (1.0 / (1.0 + exp(-norm[(v + i) / P.group])));
            }
        }
        return out;
    }
    if (v + 4u <= P.k) {
        out = vec4<f32>(x[v], x[v + 1u], x[v + 2u], x[v + 3u]);
        let n = vec4<f32>(norm[v], norm[v + 1u], norm[v + 2u], norm[v + 3u]);
        if (NORM) {
            out = (n + P.offset) * (out * inv);
        }
        if (GLU) {
            out = out / (1.0 + exp(-out)) * n;
        }
        return out;
    }
    for (var i = 0u; i < 4u; i++) {
        if (v + i < P.k) {
            out[i] = x[v + i];
            if (NORM) {
                out[i] = (norm[v + i] + P.offset) * (out[i] * inv);
            }
            if (GLU) {
                out[i] = out[i] / (1.0 + exp(-out[i])) * norm[v + i];
            }
        }
    }
    return out;
}

{{FORMAT}}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let r0 = (wg.x + wg.y * nwg.x) * ROWS;
    var inv = 1.0;
    if (NORM) {
        var s = 0.0;
        for (var i = tid; i < P.k; i += WG) {
            s += x[i] * x[i];
        }
        part[tid] = s;
        workgroupBarrier();
        for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
            if (tid < stride) {
                part[tid] += part[tid + stride];
            }
            workgroupBarrier();
        }
        inv = 1.0 / sqrt(part[0] / f32(P.k) + P.eps);
        workgroupBarrier();
    }
    // Eight groups of 32 threads; group g computes rows r0 + 2g and
    // r0 + 2g + 1, sharing each activation load between its two rows. A
    // group (rather than the whole workgroup) per row keeps every thread
    // busy for rows of 256 values and more.
    let g = tid / TPR;
    let lane = tid % TPR;
    let ra = r0 + 2u * g;
    var acc = vec2<f32>(0.0);
    if (ra + 1u < P.rows) {
        for (var u = lane; u < P.units; u += TPR) {
            let v0 = u * 8u;
            let xa = load_x(v0, inv);
            let xb = load_x(v0 + 4u, inv);
            let q0 = deq8(ra, v0);
            let q1 = deq8(ra + 1u, v0);
            acc += vec2<f32>(
                dot(q0[0], xa) + dot(q0[1], xb),
                dot(q1[0], xa) + dot(q1[1], xb),
            );
        }
    } else if (ra < P.rows) {
        for (var u = lane; u < P.units; u += TPR) {
            let v0 = u * 8u;
            let q0 = deq8(ra, v0);
            acc.x += dot(q0[0], load_x(v0, inv)) + dot(q0[1], load_x(v0 + 4u, inv));
        }
    }
    part[tid] = acc.x;
    part[WG + tid] = acc.y;
    workgroupBarrier();
    for (var stride = TPR / 2u; stride > 0u; stride /= 2u) {
        if (lane < stride) {
            part[tid] += part[tid + stride];
            part[WG + tid] += part[WG + tid + stride];
        }
        workgroupBarrier();
    }
    if (lane < 2u && ra + lane < P.rows) {
        let o = P.y_off + ra + lane;
        var v = part[lane * WG + g * TPR];
        if (RESIDUAL) {
            v = residual[o] + v;
        }
        y[o] = v;
    }
}
