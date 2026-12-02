// Nearest-neighbour upsampling of a channels-last image by an integer
// factor: output pixel (y, x) copies input pixel (y / factor, x / factor).

struct Params {
    n: u32,         // output values
    channels: u32,
    width: u32,     // input width
    factor: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= P.n) {
        return;
    }
    let c = i % P.channels;
    let pixel = i / P.channels;
    let out_w = P.width * P.factor;
    let oy = pixel / out_w;
    let ox = pixel % out_w;
    y[i] = x[((oy / P.factor) * P.width + ox / P.factor) * P.channels + c];
}
