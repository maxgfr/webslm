// The rotation of an int4 KV cache (`webslm_ops::KvDtype::Int4`), shared
// by the kernels that read or write int4 pages (prepended to them): one
// head of `d` channels held in `rot`, rotated by a workgroup of `ROT_WG`
// threads in the order of `webslm_ops::reference::kv_rotate` (signs, then
// Walsh–Hadamard butterflies of distance 1, 2, 4... within blocks of
// `block` channels, then the scale `1 / sqrt(block)` the host passes).
//
// Every function is called in uniform control flow (it holds barriers).

const ROT_WG: u32 = 64u;

var<workgroup> rot: array<f32, 256>;

// The sign of channel `c`, as `kv_rotation_sign` computes it.
fn rot_sign(c: u32) -> f32 {
    var h = (c + 1u) * 0x9e3779b1u;
    h ^= h >> 15u;
    h *= 0x85ebca77u;
    h ^= h >> 13u;
    return select(1.0, -1.0, (h & 0x80000000u) != 0u);
}

// The unnormalized Hadamard transform of each block of `rot[0..d]`.
fn rot_hadamard(tid: u32, d: u32, block: u32) {
    workgroupBarrier();
    for (var len = 1u; len < block; len *= 2u) {
        for (var i = tid; i < d / 2u; i += ROT_WG) {
            let j = (i / len) * 2u * len + i % len;
            let a = rot[j];
            let b = rot[j + len];
            rot[j] = a + b;
            rot[j + len] = a - b;
        }
        workgroupBarrier();
    }
}

// Rotates `rot[0..d]` in place.
fn rot_forward(tid: u32, d: u32, block: u32, scale: f32) {
    workgroupBarrier();
    for (var c = tid; c < d; c += ROT_WG) {
        rot[c] = rot[c] * rot_sign(c);
    }
    rot_hadamard(tid, d, block);
    for (var c = tid; c < d; c += ROT_WG) {
        rot[c] = rot[c] * scale;
    }
    workgroupBarrier();
}

// Rotates `rot[0..d]` back in place.
fn rot_inverse(tid: u32, d: u32, block: u32, scale: f32) {
    rot_hadamard(tid, d, block);
    for (var c = tid; c < d; c += ROT_WG) {
        rot[c] = rot[c] * scale * rot_sign(c);
    }
    workgroupBarrier();
}
