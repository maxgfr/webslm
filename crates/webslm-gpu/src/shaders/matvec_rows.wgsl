// y = x · Wᵀ for a few activation rows (a speculative verification pass,
// a short prompt), weights in any format, with the same fusions as
// `matvec.wgsl` (RMSNorm of each row of x before, SwiGLU input, residual
// add after, and the attention output gate `x * sigmoid(g)`, `g` from
// `norm` with one value per `P.group` activations of a row).
//
// One workgroup computes COLS consecutive output columns, a group of TPR
// threads per column. The activations are staged in workgroup memory
// TILE values at a time for every row (normalized, or turned into
// `silu(gate) * up`, once per workgroup); each thread then decodes 8
// weights of its column at a time (`deq8`) and multiplies them against
// every row. The weights are read once for all rows, and what grows with
// the rows is a multiply-add per weight and row from workgroup memory, so
// a pass over a few rows costs little more than one (the register-tiled
// `matmul.wgsl` starts one workgroup per 64 columns, too few for a handful
// of rows; `matvec.wgsl`'s reduction tree per row and its activation loads
// from storage per pair of columns grow with the rows). The partial sums of
// a column are reduced for every row at once.
//
// MROWS (2, 4 or 8) bounds the rows; `P.m` rows are used.

struct Params {
    rows: u32,       // rows of this weight chunk
    k: u32,          // values per row (activation width)
    units: u32,      // ceil(k / 8)
    row_words: u32,
    blocks: u32,     // blocks (or super-blocks) per row
    scale_off: u32,
    y_off: u32,      // first output column of this chunk
    m: u32,          // activation rows (<= MROWS)
    eps: f32,        // NORM: epsilon
    offset: f32,     // NORM: 1.0 for `x * (1 + w)`, 0.0 otherwise
    y_stride: u32,   // output columns of every chunk
    group: u32,      // GATE: activations per gate value
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> norm: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const WG: u32 = 256u;
// Threads per output column, and columns per workgroup.
const TPR: u32 = {{TPR}}u;
const COLS: u32 = WG / TPR;
// Activation values staged per step (one per thread).
const TILE: u32 = WG;
const MROWS: u32 = {{MROWS}}u;
const NORM: bool = {{NORM}};
// SwiGLU input: x holds the gate and `norm` the up projection (one row
// per row of x); the activations are `silu(gate) * up`.
const GLU: bool = {{GLU}};
const RESIDUAL: bool = {{RESIDUAL}};
const GATE: bool = {{GATE}};

// Staged activations `[row][value]`, then partial sums `[row][thread]`.
var<workgroup> xs: array<f32, MROWS * TILE>;
var<workgroup> invs: array<f32, MROWS>;

{{FORMAT}}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let col = (wg.x + wg.y * nwg.x) * COLS + tid / TPR;
    let lane = tid % TPR;
    if (NORM) {
        // The mean square of every row, reduced together.
        var s: array<f32, MROWS>;
        for (var r = 0u; r < MROWS; r++) {
            s[r] = 0.0;
        }
        for (var i = tid; i < P.k; i += WG) {
            for (var r = 0u; r < MROWS; r++) {
                if (r < P.m) {
                    let v = x[r * P.k + i];
                    s[r] += v * v;
                }
            }
        }
        for (var r = 0u; r < MROWS; r++) {
            xs[r * WG + tid] = s[r];
        }
        workgroupBarrier();
        for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
            if (tid < stride) {
                for (var r = 0u; r < MROWS; r++) {
                    xs[r * WG + tid] += xs[r * WG + tid + stride];
                }
            }
            workgroupBarrier();
        }
        if (tid < MROWS) {
            invs[tid] = 1.0 / sqrt(xs[tid * WG] / f32(P.k) + P.eps);
        }
        workgroupBarrier();
    }
    var acc: array<f32, MROWS>;
    for (var r = 0u; r < MROWS; r++) {
        acc[r] = 0.0;
    }
    for (var t0 = 0u; t0 < P.k; t0 += TILE) {
        let v = t0 + tid;
        for (var r = 0u; r < MROWS; r++) {
            var a = 0.0;
            if (r < P.m && v < P.k) {
                a = x[r * P.k + v];
                if (NORM) {
                    a = (norm[v] + P.offset) * (a * invs[r]);
                }
                if (GLU) {
                    a = a / (1.0 + exp(-a)) * norm[r * P.k + v];
                }
                if (GATE) {
                    let g = norm[r * (P.k / P.group) + v / P.group];
                    a = a * (1.0 / (1.0 + exp(-g)));
                }
            }
            xs[r * TILE + tid] = a;
        }
        workgroupBarrier();
        if (col < P.rows) {
            for (var u = lane; u < TILE / 8u; u += TPR) {
                let v0 = t0 + u * 8u;
                if (v0 < P.k) {
                    let q = deq8(col, v0);
                    for (var r = 0u; r < MROWS; r++) {
                        if (r < P.m) {
                            let b = r * TILE + u * 8u;
                            let xa = vec4<f32>(xs[b], xs[b + 1u], xs[b + 2u], xs[b + 3u]);
                            let xb = vec4<f32>(xs[b + 4u], xs[b + 5u], xs[b + 6u], xs[b + 7u]);
                            acc[r] += dot(q[0], xa) + dot(q[1], xb);
                        }
                    }
                }
            }
        }
        workgroupBarrier();
    }
    for (var r = 0u; r < MROWS; r++) {
        xs[r * WG + tid] = acc[r];
    }
    workgroupBarrier();
    for (var stride = TPR / 2u; stride > 0u; stride /= 2u) {
        if (lane < stride) {
            for (var r = 0u; r < MROWS; r++) {
                xs[r * WG + tid] += xs[r * WG + tid + stride];
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u && col < P.rows) {
        for (var r = 0u; r < MROWS; r++) {
            if (r < P.m) {
                let o = r * P.y_stride + P.y_off + col;
                var v = xs[r * WG + tid];
                if (RESIDUAL) {
                    v = residual[o] + v;
                }
                y[o] = v;
            }
        }
    }
}
