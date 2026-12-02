// 2-D convolution as an implicit matrix product: y = patches(x) · Wᵀ + b,
// where row `p` of patches(x) holds the input values under the kernel at
// output pixel `p` (taps in (ky, kx, channel) order, zeros outside the
// image), gathered on the fly instead of materialized (im2col). Images are
// channels last: `[height * width, channels]`. The tiling is the one of
// `matmul.wgsl` (64 x 64 output tiles, 4 x 4 outputs per thread, k in
// steps of 32), only the loads of x differ. After the register-tiled
// matmul of ggml's WebGPU backend (`mul_mat_reg_tile.wgsl`), MIT, see
// THIRD_PARTY.md.

struct Params {
    m: u32,          // output pixels
    rows: u32,       // weight rows (output channels) in this chunk
    k: u32,          // patch length: kernel * kernel * cin
    kp: u32,         // stored values per weight row (k rounded up to 8)
    row_words: u32,
    blocks: u32,
    scale_off: u32,
    y_off: u32,      // first output channel of this chunk
    y_stride: u32,   // output channels (all chunks)
    height: u32,
    width: u32,
    cin: u32,
    out_w: u32,
    kernel: u32,
    stride: u32,
    padding: u32,
    has_bias: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

// Value `kk` of the patch of output pixel `p` (p < m, kk < k).
fn patch_value(p: u32, kk: u32) -> f32 {
    let tap = kk / P.cin;
    let c = kk - tap * P.cin;
    let ky = tap / P.kernel;
    let kx = tap - ky * P.kernel;
    let oy = p / P.out_w;
    let ox = p - oy * P.out_w;
    let iy = i32(oy * P.stride + ky) - i32(P.padding);
    let ix = i32(ox * P.stride + kx) - i32(P.padding);
    if (iy < 0 || ix < 0 || iy >= i32(P.height) || ix >= i32(P.width)) {
        return 0.0;
    }
    return x[(u32(iy) * P.width + u32(ix)) * P.cin + c];
}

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
        if (xr < P.m && v0 + 8u <= P.k && P.cin % 8u == 0u) {
            // The 8 values share one tap: one bounds check, 8 contiguous
            // channels.
            let tap = v0 / P.cin;
            let c = v0 - tap * P.cin;
            let ky = tap / P.kernel;
            let kx = tap - ky * P.kernel;
            let oy = xr / P.out_w;
            let ox = xr - oy * P.out_w;
            let iy = i32(oy * P.stride + ky) - i32(P.padding);
            let ix = i32(ox * P.stride + kx) - i32(P.padding);
            let inside = iy >= 0 && ix >= 0 && iy < i32(P.height) && ix < i32(P.width);
            var b = 0u;
            if (inside) {
                b = (u32(iy) * P.width + u32(ix)) * P.cin + c;
            }
            for (var e = 0u; e < 8u; e++) {
                var v = 0.0;
                if (inside) {
                    v = x[b + e];
                }
                xs[(lpart * 8u + e) * BM + lrow] = v;
            }
        } else {
            for (var e = 0u; e < 8u; e++) {
                var v = 0.0;
                if (xr < P.m && v0 + e < P.k) {
                    v = patch_value(xr, v0 + e);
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
                var b = 0.0;
                if (P.has_bias == 1u) {
                    b = bias[P.y_off + col];
                }
                y[row * P.y_stride + P.y_off + col] = acc[i][j] + b;
            }
        }
    }
}
