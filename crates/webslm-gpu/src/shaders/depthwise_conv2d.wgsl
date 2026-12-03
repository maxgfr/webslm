// Depthwise 2-D convolution of a channels-last image: output value
// (pixel, c) sums `kernel x kernel` taps of channel c (`w[c][ky * kernel +
// kx]`) around the pixel, zero outside the image, plus the bias. One thread
// per output value.

struct Params {
    n: u32,           // output values
    channels: u32,
    height: u32,
    width: u32,
    out_width: u32,
    kernel: u32,
    stride: u32,
    padding: u32,
    has_bias: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.n) {
        return;
    }
    let c = P.channels;
    let ch = i % c;
    let pixel = i / c;
    let oy = pixel / P.out_width;
    let ox = pixel % P.out_width;
    let k = P.kernel;
    var acc = 0.0;
    if (P.has_bias == 1u) {
        acc = bias[ch];
    }
    for (var ky = 0u; ky < k; ky++) {
        let iy = i32(oy * P.stride + ky) - i32(P.padding);
        if (iy < 0 || iy >= i32(P.height)) {
            continue;
        }
        for (var kx = 0u; kx < k; kx++) {
            let ix = i32(ox * P.stride + kx) - i32(P.padding);
            if (ix < 0 || ix >= i32(P.width)) {
                continue;
            }
            acc += x[(u32(iy) * P.width + u32(ix)) * c + ch] * w[ch * k * k + ky * k + kx];
        }
    }
    y[i] = acc;
}
