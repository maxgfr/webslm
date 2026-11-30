// y = x · Wᵀ for several activation rows (prefill), weights in any format.
//
// Shared-memory tiling with register blocking: a workgroup of 256 threads
// (16 x 16) computes a BM x BN output tile, walking k in steps of TK. Each
// step stages BM rows of x and BN decoded weight rows (`deq8`, 8 values
// per thread) in workgroup memory, stored k-major so the inner loop reads
// consecutive addresses; each thread then accumulates a TM x TN block of
// outputs in f32, its rows and columns strided by 16 to avoid bank
// conflicts. TM = 4 and TK = 32 give 64 x 64 tiles; larger register
// blocks spill on Apple GPUs. After the register-tiled matmul of ggml's WebGPU
// backend (`mul_mat_reg_tile.wgsl`), MIT, see THIRD_PARTY.md.

struct Params {
    m: u32,          // activation rows
    rows: u32,       // weight rows in this chunk
    k: u32,          // activation width
    kp: u32,         // stored values per weight row (k rounded up to 8)
    row_words: u32,
    blocks: u32,
    scale_off: u32,
    y_off: u32,      // first output column of this chunk
    y_stride: u32,   // output columns (all chunks)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

const TM: u32 = {{TM}}u;
const BM: u32 = 16u * TM;
const BN: u32 = 16u * TM;
const TK: u32 = {{TK}}u;
// Loading role: 8 consecutive values of one tile row per thread.
const PARTS: u32 = TK / 8u;

var<workgroup> xs: array<f32, BM * TK>; // [TK][BM]
var<workgroup> ws: array<f32, BN * TK>; // [TK][BN]

{{FORMAT}}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n0 = wg.x * BN;
    let m0 = wg.y * BM;
    let tr = tid / 16u;
    let tc = tid % 16u;
    let lrow = tid / PARTS;
    let lpart = tid % PARTS;
    var acc: array<array<f32, TM>, TM>;
    let steps = (P.k + TK - 1u) / TK;
    for (var t = 0u; t < steps; t++) {
        let v0 = t * TK + lpart * 8u;
        let xr = m0 + lrow;
        if (xr < P.m && v0 + 8u <= P.k) {
            let b = xr * P.k + v0;
            for (var e = 0u; e < 8u; e++) {
                xs[(lpart * 8u + e) * BM + lrow] = x[b + e];
            }
        } else {
            for (var e = 0u; e < 8u; e++) {
                var v = 0.0;
                if (xr < P.m && v0 + e < P.k) {
                    v = x[xr * P.k + v0 + e];
                }
                xs[(lpart * 8u + e) * BM + lrow] = v;
            }
        }
        let wr = n0 + lrow;
        var q = array<vec4<f32>, 2>(vec4<f32>(0.0), vec4<f32>(0.0));
        if (wr < P.rows && v0 < P.kp) {
            q = deq8(wr, v0);
        }
        for (var e = 0u; e < 4u; e++) {
            ws[(lpart * 8u + e) * BN + lrow] = q[0][e];
            ws[(lpart * 8u + 4u + e) * BN + lrow] = q[1][e];
        }
        workgroupBarrier();
        for (var kk = 0u; kk < TK; kk++) {
            var a: array<f32, TM>;
            var b: array<f32, TM>;
            for (var i = 0u; i < TM; i++) {
                a[i] = xs[kk * BM + tr + 16u * i];
                b[i] = ws[kk * BN + tc + 16u * i];
            }
            for (var i = 0u; i < TM; i++) {
                for (var j = 0u; j < TM; j++) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < TM; i++) {
        let row = m0 + tr + 16u * i;
        for (var j = 0u; j < TM; j++) {
            let col = n0 + tc + 16u * j;
            if (row < P.m && col < P.rows) {
                y[row * P.y_stride + P.y_off + col] = acc[i][j];
            }
        }
    }
}
