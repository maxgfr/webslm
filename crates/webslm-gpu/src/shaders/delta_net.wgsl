// Gated DeltaNet recurrence (Qwen3.5 linear attention), the recurrent form
// of `transformers`' `torch_recurrent_gated_delta_rule`, over `m` positions.
//
// Workgroup (h, block) owns value head h and `COLS` columns of its
// `[k_head_dim, v_head_dim]` state. Thread (part, c) keeps the rows
// `part * dk / PARTS ..` of column `block * COLS + c` in registers for the
// whole call: the state is read once and written once, and the positions
// run one after the other. Per position, the workgroup loads its query and
// key head (SiLU, then L2-normalized) and, for each column j:
//   S[:, j] *= exp(g);  kv = S[:, j] . k;  delta = beta * (v_j - kv);
//   S[:, j] += k * delta;  out_j = S[:, j] . q,
// the two dot products summed over the `PARTS` threads of the column in
// a fixed order. The state is read from `old_state` and written to
// `new_state` (the op is functional: the caller may keep the old state).

struct Params {
    m: u32,
    k_heads: u32,
    v_heads: u32,
    dk: u32,
    dv: u32,
    width: u32,   // columns of qkv: 2 * k_heads * dk + v_heads * dv
    // Gate `a` of position t, head h at `a[t * a_stride + a_col + h]`, and
    // `b` likewise: two tensors, or one packed `[b, a]` bound twice.
    a_stride: u32,
    a_col: u32,
    b_stride: u32,
    b_col: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> a_log: array<f32>;
@group(0) @binding(4) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(5) var<storage, read> old_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> new_state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> P: Params;

const COLS: u32 = 32u;
const PARTS: u32 = 4u;
const WG: u32 = 128u;      // COLS * PARTS
const MAX_DK: u32 = 256u;
const MAX_ROWS: u32 = 64u; // MAX_DK / PARTS

var<workgroup> qs: array<f32, MAX_DK>;
var<workgroup> ks: array<f32, MAX_DK>;
var<workgroup> red: array<vec2<f32>, WG>;
var<workgroup> partial: array<f32, WG>;

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

// Sums of `v.x` and `v.y` over the workgroup.
fn reduce_sum2(tid: u32, v: vec2<f32>) -> vec2<f32> {
    red[tid] = v;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

// Sum of the PARTS partial values of column c, in part order.
fn column_sum(c: u32) -> f32 {
    var s = 0.0;
    for (var part = 0u; part < PARTS; part++) {
        s += partial[part * COLS + c];
    }
    return s;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let h = wg.x;
    let c = tid % COLS;
    let part = tid / COLS;
    let j = wg.y * COLS + c;
    let dk = P.dk;
    let dv = P.dv;
    let rows = dk / PARTS;
    let r0 = part * rows;
    let kh = h / (P.v_heads / P.k_heads);
    let owns = j < dv;
    let base = h * dk * dv;
    var s: array<f32, MAX_ROWS>;
    if (owns) {
        for (var r = 0u; r < rows; r++) {
            s[r] = old_state[base + (r0 + r) * dv + j];
        }
    }
    let q_scale = 1.0 / sqrt(f32(dk));
    let neg_a = -exp(a_log[h]);
    for (var t = 0u; t < P.m; t++) {
        let row = t * P.width;
        var sq = 0.0;
        var sk = 0.0;
        for (var i = tid; i < dk; i += WG) {
            let qv = silu(qkv[row + kh * dk + i]);
            let kv = silu(qkv[row + P.k_heads * dk + kh * dk + i]);
            qs[i] = qv;
            ks[i] = kv;
            sq += qv * qv;
            sk += kv * kv;
        }
        let sums = reduce_sum2(tid, vec2<f32>(sq, sk));
        let q_inv = 1.0 / sqrt(sums.x + 1.0e-6);
        let k_inv = 1.0 / sqrt(sums.y + 1.0e-6);
        for (var i = tid; i < dk; i += WG) {
            qs[i] = qs[i] * q_inv * q_scale;
            ks[i] = ks[i] * k_inv;
        }
        workgroupBarrier();

        let beta = 1.0 / (1.0 + exp(-b[t * P.b_stride + P.b_col + h]));
        let x = a[t * P.a_stride + P.a_col + h] + dt_bias[h];
        var softplus = x;
        if (x <= 20.0) {
            softplus = log(1.0 + exp(x));
        }
        let decay = exp(neg_a * softplus);
        // Decay, then read the column with the key.
        var kv = 0.0;
        for (var r = 0u; r < rows; r++) {
            s[r] = s[r] * decay;
            kv += s[r] * ks[r0 + r];
        }
        partial[tid] = kv;
        workgroupBarrier();
        var vj = 0.0;
        if (owns) {
            vj = silu(qkv[row + 2u * P.k_heads * dk + h * dv + j]);
        }
        let delta = (vj - column_sum(c)) * beta;
        workgroupBarrier();
        // Write the association, then read the column with the query.
        var o = 0.0;
        for (var r = 0u; r < rows; r++) {
            s[r] = s[r] + ks[r0 + r] * delta;
            o += s[r] * qs[r0 + r];
        }
        partial[tid] = o;
        workgroupBarrier();
        if (owns && part == 0u) {
            out[(t * P.v_heads + h) * dv + j] = column_sum(c);
        }
        // The next position overwrites `qs`, `ks` and `partial`.
        workgroupBarrier();
    }
    if (owns) {
        for (var r = 0u; r < rows; r++) {
            new_state[base + (r0 + r) * dv + j] = s[r];
        }
    }
}
