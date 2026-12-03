// C = op(A) · op(B) between two f32 tensors, for training (`TrainBackend::gemm`):
// op(A) is [M, K], op(B) is [K, N], C is [M, N]. A is stored [M, K], or
// [K, M] when TA is true; B is stored [K, N], or [N, K] when TB is true.
//
// Shared-memory tiling with register blocking, like matmul.wgsl: 256
// threads (16 x 16) compute a 64 x 64 tile of C, walking K in steps of TK.
// Each step stages a 64 x TK tile of op(A) and a TK x 64 tile of op(B) in
// workgroup memory, k-major; each thread accumulates a 4 x 4 block of
// outputs in f32, rows and columns strided by 16. Loads are ordered so that
// consecutive threads read consecutive addresses whatever the transposes.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

const TA: bool = {{TA}};
const TB: bool = {{TB}};
const TM: u32 = 4u;
const BM: u32 = 64u;
const BN: u32 = 64u;
const TK: u32 = 16u;

var<workgroup> as_: array<f32, BM * TK>; // [TK][BM]
var<workgroup> bs: array<f32, BN * TK>;  // [TK][BN]

fn load_a(row: u32, kk: u32) -> f32 {
    if (row >= P.m || kk >= P.k) {
        return 0.0;
    }
    if (TA) {
        return a[kk * P.m + row];
    }
    return a[row * P.k + kk];
}

fn load_b(kk: u32, col: u32) -> f32 {
    if (col >= P.n || kk >= P.k) {
        return 0.0;
    }
    if (TB) {
        return b[col * P.k + kk];
    }
    return b[kk * P.n + col];
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n0 = wg.x * BN;
    let m0 = wg.y * BM;
    let tr = tid / 16u;
    let tc = tid % 16u;
    var acc: array<array<f32, TM>, TM>;
    let steps = (P.k + TK - 1u) / TK;
    for (var t = 0u; t < steps; t++) {
        let k0 = t * TK;
        for (var e = 0u; e < 4u; e++) {
            let idx = tid + e * 256u;
            // op(A) tile element (r, kk).
            var r: u32;
            var kk: u32;
            if (TA) {
                r = idx % BM;
                kk = idx / BM;
            } else {
                r = idx / TK;
                kk = idx % TK;
            }
            as_[kk * BM + r] = load_a(m0 + r, k0 + kk);
            // op(B) tile element (kk, col).
            var col: u32;
            if (TB) {
                kk = idx % TK;
                col = idx / TK;
            } else {
                col = idx % BN;
                kk = idx / BN;
            }
            bs[kk * BN + col] = load_b(k0 + kk, n0 + col);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < TK; kk++) {
            var av: array<f32, TM>;
            var bv: array<f32, TM>;
            for (var i = 0u; i < TM; i++) {
                av[i] = as_[kk * BM + tr + 16u * i];
                bv[i] = bs[kk * BN + tc + 16u * i];
            }
            for (var i = 0u; i < TM; i++) {
                for (var j = 0u; j < TM; j++) {
                    acc[i][j] += av[i] * bv[j];
                }
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < TM; i++) {
        let row = m0 + tr + 16u * i;
        for (var j = 0u; j < TM; j++) {
            let col = n0 + tc + 16u * j;
            if (row < P.m && col < P.n) {
                c[row * P.n + col] = acc[i][j];
            }
        }
    }
}
