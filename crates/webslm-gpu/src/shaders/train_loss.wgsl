// Per-token losses and their gradient with respect to the logits
// (`TrainBackend::token_loss`), one workgroup per row:
// loss = ce · (lse - z_target) + kl · KL(teacher ‖ softmax(z)).
//
// TEACHER 0: no teacher; 1: teacher logits over the vocabulary (`ta`);
// 2: top-k ids (`ta`, as f32) and probabilities (`tb`) with the remaining
// mass in a tail bucket (neoteny's coarse KL). The top-k terms and the
// cross-entropy's one-hot are added by thread 0 after the dense part is
// written.

struct Params {
    rows: u32,
    vocab: u32,
    k: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read> coefs: array<f32>;
@group(0) @binding(3) var<storage, read> ta: array<f32>;
@group(0) @binding(4) var<storage, read> tb: array<f32>;
@group(0) @binding(5) var<storage, read_write> loss: array<f32>;
@group(0) @binding(6) var<storage, read_write> grad: array<f32>;
@group(0) @binding(7) var<uniform> P: Params;

const TEACHER: u32 = {{TEACHER}}u;
const WG: u32 = 256u;

var<workgroup> red: array<f32, WG>;
var<workgroup> topk: vec4<f32>; // total, c, value, unused

fn reduce_max(tid: u32, x: f32) -> f32 {
    red[tid] = x;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            red[tid] = max(red[tid], red[tid + s]);
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn reduce_sum(tid: u32, x: f32) -> f32 {
    red[tid] = x;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= P.rows) {
        return;
    }
    let base = row * P.vocab;
    let ce = coefs[2u * row];
    let kl = coefs[2u * row + 1u];
    let tgt = targets[row];
    let has_target = tgt >= 0.0 && ce != 0.0;
    var ce_q = 0.0;
    if (has_target) {
        ce_q = ce;
    }

    var mx = -3.0e38;
    for (var j = tid; j < P.vocab; j += WG) {
        mx = max(mx, z[base + j]);
    }
    let zmax = reduce_max(tid, mx);
    var se = 0.0;
    for (var j = tid; j < P.vocab; j += WG) {
        se += exp(z[base + j] - zmax);
    }
    let lse = zmax + log(reduce_sum(tid, se));

    var value = 0.0;
    if (TEACHER == 1u) {
        var tm = -3.0e38;
        for (var j = tid; j < P.vocab; j += WG) {
            tm = max(tm, ta[base + j]);
        }
        let tmax = reduce_max(tid, tm);
        var ts = 0.0;
        for (var j = tid; j < P.vocab; j += WG) {
            ts += exp(ta[base + j] - tmax);
        }
        let tlse = tmax + log(reduce_sum(tid, ts));
        var part = 0.0;
        for (var j = tid; j < P.vocab; j += WG) {
            let lq = z[base + j] - lse;
            let lp = ta[base + j] - tlse;
            let q = exp(lq);
            let p = exp(lp);
            part += p * (lp - lq);
            grad[base + j] = ce_q * q + kl * (q - p);
        }
        value = reduce_sum(tid, part);
    } else if (TEACHER == 2u) {
        if (tid == 0u) {
            let kb = row * P.k;
            var v = 0.0;
            var p_sum = 0.0;
            var q_sum = 0.0;
            for (var t = 0u; t < P.k; t++) {
                let lq = z[base + u32(ta[kb + t])] - lse;
                q_sum += exp(lq);
                let p = max(tb[kb + t], 0.0);
                p_sum += p;
                if (p > 0.0) {
                    v += p * (log(max(p, 1e-30)) - lq);
                }
            }
            let r = max(1.0 - p_sum, 0.0);
            let raw_tail = 1.0 - q_sum;
            let q_tail = max(raw_tail, 1e-12);
            var c = 0.0;
            if (r > 1e-9) {
                v += r * (log(max(r, 1e-30)) - log(q_tail));
                if (raw_tail >= 1e-12) {
                    c = r / q_tail;
                }
            }
            topk = vec4<f32>(-p_sum + c * q_sum, c, v, 0.0);
        }
        workgroupBarrier();
        let total = topk.x;
        value = topk.z;
        for (var j = tid; j < P.vocab; j += WG) {
            let q = exp(z[base + j] - lse);
            grad[base + j] = ce_q * q - kl * q * total;
        }
    } else {
        for (var j = tid; j < P.vocab; j += WG) {
            grad[base + j] = ce_q * exp(z[base + j] - lse);
        }
    }
    storageBarrier();
    workgroupBarrier();
    if (tid == 0u) {
        var l = 0.0;
        if (TEACHER != 0u) {
            l = kl * value;
        }
        if (TEACHER == 2u && kl != 0.0) {
            let kb = row * P.k;
            let c = topk.y;
            for (var t = 0u; t < P.k; t++) {
                let id = u32(ta[kb + t]);
                let q = exp(z[base + id] - lse);
                let p = max(tb[kb + t], 0.0);
                var gk = c * q;
                if (p > 0.0) {
                    gk -= p;
                }
                grad[base + id] += kl * gk;
            }
        }
        if (has_target) {
            let t = u32(tgt);
            l += ce * (lse - z[base + t]);
            grad[base + t] -= ce;
        }
        if (ce == 0.0 && kl == 0.0) {
            l = 0.0;
        }
        loss[row] = l;
    }
    storageBarrier();
    workgroupBarrier();
    if (ce == 0.0 && kl == 0.0) {
        for (var j = tid; j < P.vocab; j += WG) {
            grad[base + j] = 0.0;
        }
    }
}
