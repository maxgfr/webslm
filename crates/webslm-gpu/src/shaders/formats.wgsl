// Weight decoding, one function per storage format. The Rust side keeps
// exactly one of the `deq8_*` functions (renamed `deq8`) and prepends it to
// the kernel that reads weights.
//
// Every format is stored as an array of u32 words (`w`) with two regions:
// the values of each row (`row_words` words per row), then, from word
// `scale_off`, the per-block scales. `deq8(row, v0)` returns the 8 values
// `v0..v0 + 8` of row `row` of the chunk (`v0` a multiple of 8) as f32.
//
// Layouts (see crates/webslm-gpu/src/weights.rs):
// - f32: one word per value, rows padded to a multiple of 8 values;
// - f16, bf16: two values per word (low half first);
// - q8_0: 8 words of i8 per 32-value block; one f16 scale per block, two
//   per word;
// - q4_0: 4 words of nibbles per block (ggml order: byte j holds value j
//   in its low nibble and value j + 16 in its high nibble); f16 scales;
// - q4_0_16: 2 words of nibbles per 16-value block (byte j holds value j
//   low and value j + 8 high); f16 scales;
// - q4_1: q4_0 nibbles; one word per block holding the f16 scale (low)
//   and the f16 minimum (high);
// - q4_k: 32 words of nibbles per 256-value super-block (ggml order); four
//   words per super-block: f16 d and dmin, then the 12 bytes of packed
//   6-bit scales and minimums.

fn sext8(v: u32, shift: u32) -> f32 {
    return f32(bitcast<i32>(v << (24u - shift)) >> 24u);
}

fn bytes_i8(v: u32) -> vec4<f32> {
    return vec4<f32>(sext8(v, 0u), sext8(v, 8u), sext8(v, 16u), sext8(v, 24u));
}

fn nibbles(v: u32, shift: u32) -> vec4<f32> {
    let n = v >> shift;
    return vec4<f32>(
        f32(n & 15u),
        f32((n >> 8u) & 15u),
        f32((n >> 16u) & 15u),
        f32((n >> 24u) & 15u),
    );
}

fn f16_at(index: u32) -> f32 {
    let pair = unpack2x16float(w[P.scale_off + index / 2u]);
    return select(pair.x, pair.y, (index & 1u) == 1u);
}

fn deq8_f32(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let b = row * P.row_words + v0;
    return array<vec4<f32>, 2>(
        bitcast<vec4<f32>>(vec4<u32>(w[b], w[b + 1u], w[b + 2u], w[b + 3u])),
        bitcast<vec4<f32>>(vec4<u32>(w[b + 4u], w[b + 5u], w[b + 6u], w[b + 7u])),
    );
}

fn deq8_f16(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let b = row * P.row_words + v0 / 2u;
    return array<vec4<f32>, 2>(
        vec4<f32>(unpack2x16float(w[b]), unpack2x16float(w[b + 1u])),
        vec4<f32>(unpack2x16float(w[b + 2u]), unpack2x16float(w[b + 3u])),
    );
}

fn bf16_pair(v: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(v << 16u), bitcast<f32>(v & 0xffff0000u));
}

fn deq8_bf16(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let b = row * P.row_words + v0 / 2u;
    return array<vec4<f32>, 2>(
        vec4<f32>(bf16_pair(w[b]), bf16_pair(w[b + 1u])),
        vec4<f32>(bf16_pair(w[b + 2u]), bf16_pair(w[b + 3u])),
    );
}

fn deq8_q8_0(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let blk = row * P.blocks + v0 / 32u;
    let q = blk * 8u + ((v0 % 32u) / 8u) * 2u;
    let d = f16_at(blk);
    return array<vec4<f32>, 2>(bytes_i8(w[q]) * d, bytes_i8(w[q + 1u]) * d);
}

fn deq8_q4_0(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let blk = row * P.blocks + v0 / 32u;
    let off = v0 % 32u;
    let q = blk * 4u + (off % 16u) / 4u;
    let shift = (off / 16u) * 4u;
    let d = f16_at(blk);
    return array<vec4<f32>, 2>(
        (nibbles(w[q], shift) - 8.0) * d,
        (nibbles(w[q + 1u], shift) - 8.0) * d,
    );
}

fn deq8_q4_0_16(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let blk = row * P.blocks + v0 / 16u;
    let q = blk * 2u;
    let shift = ((v0 % 16u) / 8u) * 4u;
    let d = f16_at(blk);
    return array<vec4<f32>, 2>(
        (nibbles(w[q], shift) - 8.0) * d,
        (nibbles(w[q + 1u], shift) - 8.0) * d,
    );
}

fn deq8_q4_1(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let blk = row * P.blocks + v0 / 32u;
    let off = v0 % 32u;
    let q = blk * 4u + (off % 16u) / 4u;
    let shift = (off / 16u) * 4u;
    let dm = unpack2x16float(w[P.scale_off + blk]);
    return array<vec4<f32>, 2>(
        nibbles(w[q], shift) * dm.x + dm.y,
        nibbles(w[q + 1u], shift) * dm.x + dm.y,
    );
}

fn byte_of(v: u32, i: u32) -> u32 {
    return (v >> (8u * i)) & 255u;
}

fn deq8_q4_k(row: u32, v0: u32) -> array<vec4<f32>, 2> {
    let sb = row * P.blocks + v0 / 256u;
    let r = v0 % 256u;
    let group = r / 64u;
    let high = (r % 64u) / 32u;
    let q = sb * 32u + group * 8u + (r % 32u) / 4u;
    let head = P.scale_off + sb * 4u;
    let dm = unpack2x16float(w[head]);
    // Sub-block j = 2 * group + high. The 12 scale bytes follow d and
    // dmin: s0 = bytes 0..4, s1 = bytes 4..8, s2 = bytes 8..12.
    let j = 2u * group + high;
    let s0 = w[head + 1u];
    let s1 = w[head + 2u];
    let s2 = w[head + 3u];
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = byte_of(s0, j) & 63u;
        mn = byte_of(s1, j) & 63u;
    } else {
        let i = j - 4u;
        sc = (byte_of(s2, i) & 15u) | ((byte_of(s0, i) >> 6u) << 4u);
        mn = (byte_of(s2, i) >> 4u) | ((byte_of(s1, i) >> 6u) << 4u);
    }
    let d = dm.x * f32(sc);
    let m = dm.y * f32(mn);
    let shift = high * 4u;
    return array<vec4<f32>, 2>(
        d * nibbles(w[q], shift) - m,
        d * nibbles(w[q + 1u], shift) - m,
    );
}
