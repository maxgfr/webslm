// Top-k of each row (k <= 64), in two passes of the same kernel.
//
// Workgroup row `wg.y` handles row `wg.y` of the input: it reads from
// `src_stride * wg.y` on and writes from `dst_stride * wg.y` on (in u32
// words), so several rows (a speculative verification pass) are reduced
// by the same two dispatches.
//
// Pass 1 (`PAIRS` = false) reads raw values; workgroup g owns elements
// `g * chunk .. (g + 1) * chunk`, each thread up to 16 of them, strided by
// 256. Pass 2 (`PAIRS` = true) reads the (index, value) candidates of pass
// 1 with a single workgroup. Each pass extracts its k best entries one at
// a time: every thread proposes its best remaining element, a tree
// reduction picks the winner (larger value, then smaller index, like
// `torch.argmax`; NaN never wins), and its owner retires it.

struct Params {
    n: u32,          // input elements (values or pairs) per row
    chunk: u32,      // elements per workgroup
    k: u32,
    src_stride: u32, // u32 words between rows of the input
    dst_stride: u32, // u32 words between rows of the output
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> P: Params;

const WG: u32 = 256u;
const PER: u32 = 16u;
const PAIRS: bool = {{PAIRS}};
const NONE: u32 = 0xffffffffu;

var<workgroup> best_v: array<f32, WG>;
var<workgroup> best_i: array<u32, WG>;

fn better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    if (ib == NONE) {
        return ia != NONE;
    }
    if (ia == NONE) {
        return false;
    }
    return va > vb || (va == vb && ia < ib);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let start = wg.x * P.chunk;
    let end = min(start + P.chunk, P.n);
    let src0 = wg.y * P.src_stride;
    let dst0 = wg.y * P.dst_stride;
    var vals: array<f32, PER>;
    var idxs: array<u32, PER>;
    for (var e = 0u; e < PER; e++) {
        let pos = start + tid + e * WG;
        idxs[e] = NONE;
        vals[e] = 0.0;
        if (pos < end) {
            var v: f32;
            var i: u32;
            if (PAIRS) {
                i = src[src0 + 2u * pos];
                v = bitcast<f32>(src[src0 + 2u * pos + 1u]);
            } else {
                i = pos;
                v = bitcast<f32>(src[src0 + pos]);
            }
            // NaN (v != v) never wins.
            if (v == v && i != NONE) {
                vals[e] = v;
                idxs[e] = i;
            }
        }
    }
    for (var r = 0u; r < P.k; r++) {
        var bv = 0.0;
        var bi = NONE;
        var be = PER;
        for (var e = 0u; e < PER; e++) {
            if (better(vals[e], idxs[e], bv, bi)) {
                bv = vals[e];
                bi = idxs[e];
                be = e;
            }
        }
        best_v[tid] = bv;
        best_i[tid] = bi;
        workgroupBarrier();
        for (var stride = WG / 2u; stride > 0u; stride /= 2u) {
            if (tid < stride
                && better(best_v[tid + stride], best_i[tid + stride], best_v[tid], best_i[tid])) {
                best_v[tid] = best_v[tid + stride];
                best_i[tid] = best_i[tid + stride];
            }
            workgroupBarrier();
        }
        let wi = best_i[0];
        let wv = best_v[0];
        if (be < PER && bi == wi && wi != NONE) {
            idxs[be] = NONE;
        }
        if (tid == 0u) {
            let o = dst0 + 2u * (wg.x * P.k + r);
            dst[o] = wi;
            dst[o + 1u] = bitcast<u32>(wv);
        }
        workgroupBarrier();
    }
}
