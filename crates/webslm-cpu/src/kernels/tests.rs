//! Every kernel table against the scalar reference, on random shapes with
//! odd sizes and tails.

use webslm_core::quant::{BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, QK, QK_K};
use webslm_core::{HostWeight, WeightData, WeightFormat};
use webslm_ops::conformance::random;

use super::*;

/// Every table this CPU or build can run, fast and deterministic.
fn tables() -> Vec<&'static Kernels> {
    let mut all = Vec::new();
    for isa in Isa::available() {
        for deterministic in [false, true] {
            all.push(Kernels::get(isa, deterministic).unwrap());
        }
    }
    all
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// `|a - b| <= tol * (1 + |b|)` element-wise.
fn assert_close(what: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1.0 + y.abs()),
            "{what}: element {i} is {x}, expected {y}"
        );
    }
}

/// f32 results: bit-identical in unfused tables, close in fused ones.
fn check_f32(t: &Kernels, what: &str, got: &[f32], expected: &[f32]) {
    if t.fused {
        assert_close(&format!("{} {what}", t.isa), got, expected, 1e-5);
    } else {
        assert_eq!(bits(got), bits(expected), "{} {what}", t.isa);
    }
}

#[test]
fn tables_report_their_instruction_set() {
    for t in tables() {
        assert!(t.isa.is_supported());
    }
    assert!(!scalar::KERNELS.fused);
    assert!(Kernels::get(Isa::Scalar, true).is_some());
    for isa in Isa::ALL {
        assert_eq!(
            Kernels::get(isa, false).is_some(),
            isa.is_supported(),
            "{isa}"
        );
    }
}

#[test]
fn dot_and_axpy_match_the_reference() {
    for t in tables() {
        for (seed, len) in [0usize, 1, 7, 15, 16, 17, 31, 33, 64, 100, 257]
            .into_iter()
            .enumerate()
        {
            let a = random(len, 100 + seed as u64, 1.0);
            let b = random(len, 200 + seed as u64, 2.0);
            let what = format!("dot len={len}");
            check_f32(t, &what, &[(t.dot)(&a, &b)], &[scalar::dot(&a, &b)]);

            let mut y = random(len, 300 + seed as u64, 1.0);
            let mut expected = y.clone();
            (t.axpy)(0.37, &a, &mut y);
            scalar::axpy(0.37, &a, &mut expected);
            check_f32(t, &format!("axpy len={len}"), &y, &expected);
        }
    }
}

#[test]
fn f32_panels_match_the_reference() {
    for t in tables() {
        for k in [1, 5, 16, 17, 48, 100] {
            for rows in [1, 2, 3, 5] {
                for m in [1, 2, 3, 4, 7] {
                    let w = random(rows * k, (k * 31 + rows) as u64, 0.5);
                    let x = random(m * k, (k * 17 + m) as u64, 1.0);
                    let mut got = vec![f32::NAN; rows * m];
                    let mut expected = vec![f32::NAN; rows * m];
                    (t.f32_panel)(&w, &x, k, &mut got);
                    scalar::f32_panel(&w, &x, k, &mut expected);
                    let what = format!("f32 panel k={k} rows={rows} m={m}");
                    check_f32(t, &what, &got, &expected);
                    // The same rows in the lane layout: the same bits.
                    let (wl, xl) = (lanes(&w, k), lanes(&x, k));
                    let mut on_lanes = vec![f32::NAN; rows * m];
                    (t.f32_lanes)(&wl, &xl, k, &mut on_lanes);
                    assert_eq!(bits(&on_lanes), bits(&got), "{} lanes {what}", t.isa);
                }
            }
        }
    }
}

/// Rows of `k` values in the lane layout.
fn lanes(rows: &[f32], k: usize) -> Vec<f32> {
    let mut out = rows.to_vec();
    out.chunks_exact_mut(k).for_each(interleave_lanes);
    out
}

/// `y = x · Wᵀ` (`[m, n]`) through a table's GEMM, every weight row of `w`
/// (plain rows, rearranged here) in one call.
fn gemm_with(t: &Kernels, w: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    let n = w.len() / k;
    let mut y = vec![f32::NAN; m * n];
    let xp = GemmRows::pack(x, m, k);
    // SAFETY: `y` holds `m · n` values and nothing else accesses it.
    let out = unsafe { PackedOut::new(y.as_mut_ptr(), n, m, 0, n) };
    (t.f32_gemm)(&lanes(w, k), k, &xp, out);
    y
}

/// The f32 order by definition: lane `l` of 16 sums the products of the
/// values `j ≡ l (mod 16)` in index order (a multiply then an add, or one
/// fused multiply-add), the lanes combine by `scalar::reduce16`, and the
/// trailing products are summed in order (unfused) and added last.
fn gemm_by_definition(w: &[f32], x: &[f32], m: usize, k: usize, fused: bool) -> Vec<f32> {
    let n = w.len() / k;
    let full = k - k % 16;
    let mut y = vec![0f32; m * n];
    for i in 0..m {
        for r in 0..n {
            let (xi, wr) = (&x[i * k..(i + 1) * k], &w[r * k..(r + 1) * k]);
            let mut lanes = [0f32; 16];
            for j in 0..full {
                let (a, b, l) = (xi[j], wr[j], j % 16);
                lanes[l] = if fused {
                    a.mul_add(b, lanes[l])
                } else {
                    lanes[l] + a * b
                };
            }
            let mut tail = 0f32;
            for j in full..k {
                tail += xi[j] * wr[j];
            }
            y[i * n + r] = scalar::reduce16(&lanes) + tail;
        }
    }
    y
}

/// Every table's GEMM against the definition of its order, on shapes that
/// leave every remainder of the tiles (weight rows, vectors and panels of
/// activation rows, values past a multiple of four) and groups longer than
/// one tile: bit for bit for the reference and the unfused tables, and for
/// the fused ones natively (relaxed SIMD may or may not fuse: close).
#[test]
fn f32_gemm_matches_its_definition() {
    for t in tables() {
        for k in [1, 3, 4, 5, 16, 17, 100, 161] {
            for n in [1, 2, 3, 4, 5, 7, 9, 13] {
                for m in [3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
                    let w = random(n * k, (k * 31 + n) as u64, 0.5);
                    let x = random(m * k, (k * 17 + m) as u64, 1.0);
                    let got = gemm_with(t, &w, &x, m, k);
                    let what = format!("{} gemm k={k} n={n} m={m}", t.isa);
                    // Weight rows apart (`ldw > k`, NaN between them).
                    let ldw = k + 3;
                    let mut strided = vec![f32::NAN; (n - 1) * ldw + k];
                    for (r, row) in w.chunks_exact(k).enumerate() {
                        copy_interleaved(row, &mut strided[r * ldw..r * ldw + k]);
                    }
                    let mut y = vec![f32::NAN; m * n];
                    let xp = GemmRows::pack(&x, m, k);
                    // SAFETY: `y` holds `m · n` values, accessed only here.
                    (t.f32_gemm)(&strided, ldw, &xp, unsafe {
                        PackedOut::new(y.as_mut_ptr(), n, m, 0, n)
                    });
                    assert_eq!(bits(&y), bits(&got), "{what} ldw={ldw}");
                    let unfused = gemm_by_definition(&w, &x, m, k, false);
                    if !t.fused {
                        assert_eq!(bits(&got), bits(&unfused), "{what}");
                    } else if cfg!(target_arch = "wasm32") {
                        assert_close(&what, &got, &unfused, 1e-5);
                    } else {
                        let fused = gemm_by_definition(&w, &x, m, k, true);
                        assert_eq!(bits(&got), bits(&fused), "{what}");
                    }
                }
            }
        }
    }
    // Long rows, many activation rows: several groups of tiles.
    let (n, k, m) = (6, 1500, 70);
    let w = random(n * k, 3, 0.5);
    let x = random(m * k, 4, 1.0);
    let expected = gemm_by_definition(&w, &x, m, k, false);
    for t in tables() {
        let got = gemm_with(t, &w, &x, m, k);
        check_f32(t, &format!("gemm k={k} n={n} m={m}"), &got, &expected);
    }
}

/// From [`GEMM_MIN_ROWS`] activation rows on, f32 matmuls run on the GEMM
/// (the same bits as calling it), and every row gives the bits of the same
/// row alone (on the dot-product tiles), whatever the weight format or
/// layout (f32 rows plain or in the lane layout of an upload): a prefill
/// gives the bits of decoding its positions one at a time.
#[test]
fn f32_matmul_rows_do_not_depend_on_the_row_count() {
    let n = 11;
    // A tail past the 16-lane steps for f32; whole blocks for Q8_0.
    for (format, k) in [(WeightFormat::F32, 64 + 13), (WeightFormat::Q8_0, 96)] {
        let host = HostWeight::from_f32(n, k, &random(n * k, 5, 0.5), format).unwrap();
        let w = webslm_core::quant::dequantize(&host.data);
        for t in tables() {
            for m in 1..=9 {
                let what = format!("{} {format} m={m}", t.isa);
                let x = random(m * k, 6 + m as u64, 1.0);
                let got = matmul_with(t, Activations::F32, &x, m, &host);
                if m >= GEMM_MIN_ROWS {
                    assert_eq!(bits(&got), bits(&gemm_with(t, &w, &x, m, k)), "{what}");
                }
                for (i, row) in got.chunks_exact(n).enumerate() {
                    let alone = matmul_with(t, Activations::F32, &x[i * k..(i + 1) * k], 1, &host);
                    assert_eq!(bits(row), bits(&alone), "{what} row {i}");
                }
                if let Ok(lanes) = LaneWeight::from_host(host.clone()) {
                    assert_eq!(
                        bits(&matmul_lanes(t, &x, m, &lanes)),
                        bits(&got),
                        "{what} lanes"
                    );
                }
            }
        }
    }
}

/// The lane layout transposes each whole 16-value chunk as a 4 × 4 matrix
/// and leaves the tail: [`lane_slot`] says where each value goes, the
/// rearrangement is its own inverse, and a [`LaneWeight`] gives its rows
/// back in the plain order.
#[test]
fn lane_layout_transposes_each_chunk() {
    for k in [1, 15, 16, 17, 35, 48] {
        let row: Vec<f32> = (0..k).map(|v| v as f32).collect();
        let mut l = row.clone();
        interleave_lanes(&mut l);
        for (j, &v) in row.iter().enumerate() {
            assert_eq!(l[lane_slot(j, k)], v, "k={k} j={j}");
        }
        let mut copied = vec![f32::NAN; k];
        copy_interleaved(&row, &mut copied);
        assert_eq!(copied, l);
        interleave_lanes(&mut l);
        assert_eq!(l, row);
    }
    let host = HostWeight::from_f32(3, 35, &random(3 * 35, 1, 1.0), WeightFormat::F32).unwrap();
    let lanes = LaneWeight::from_host(host.clone()).unwrap();
    assert_eq!(lanes.unpack(), host);
    let mut row = vec![0f32; 35];
    lanes.dequantize_row(2, &mut row);
    let WeightData::F32(values) = &host.data else {
        unreachable!()
    };
    assert_eq!(row, values[2 * 35..]);
    let q8 = HostWeight::from_f32(1, 32, &[0.5; 32], WeightFormat::Q8_0).unwrap();
    assert_eq!(LaneWeight::from_host(q8.clone()), Err(q8));
}

/// An upload rearranges f32 weights in the lane layout in their own
/// buffer, and repacks block-quantized ones in theirs when every panel is
/// whole (a copy otherwise): the same weight as packing a copy.
#[test]
fn weights_are_rearranged_in_their_own_buffer() {
    let host = HostWeight::from_f32(8, 64, &random(8 * 64, 2, 1.0), WeightFormat::F32).unwrap();
    let WeightData::F32(values) = &host.data else {
        unreachable!()
    };
    let ptr = values.as_ptr();
    let lanes = LaneWeight::from_host(host).unwrap();
    assert_eq!(lanes.data().as_ptr(), ptr);
    for format in [
        WeightFormat::Q4_0,
        WeightFormat::Q8_0,
        WeightFormat::Q4_0_16,
    ] {
        for rows in [8, 16, 5, 13] {
            for packing in [Packing::Rows4, Packing::Rows8] {
                let w = random(rows * 96, rows as u64, 1.0);
                let host = HostWeight::from_f32(rows, 96, &w, format).unwrap();
                let expected = PackedWeight::pack(&host, packing).unwrap();
                let ptr = match &host.data {
                    WeightData::Q4_0(b) => b.as_ptr().cast::<u8>(),
                    WeightData::Q8_0(b) => b.as_ptr().cast(),
                    WeightData::Q4_0_16(b) => b.as_ptr().cast(),
                    _ => unreachable!(),
                };
                let packed = PackedWeight::pack_owned(host, packing).unwrap();
                assert_eq!(packed, expected, "{format} {packing:?} rows={rows}");
                let at = match &packed.data {
                    PackedData::Q4_0x4(b) => b.as_ptr().cast::<u8>(),
                    PackedData::Q8_0x4(b) => b.as_ptr().cast(),
                    PackedData::Q4_0x8(b) => b.as_ptr().cast(),
                    PackedData::Q8_0x8(b) => b.as_ptr().cast(),
                    PackedData::Q4_0_16x4(b) => b.as_ptr().cast(),
                    PackedData::Q4_0_16x8(b) => b.as_ptr().cast(),
                };
                let whole = rows.is_multiple_of(packing.rows());
                assert_eq!(at == ptr, whole, "{format} {packing:?} rows={rows}");
            }
        }
    }
    let f32_weight = HostWeight::from_f32(2, 32, &[0.5; 64], WeightFormat::F32).unwrap();
    assert_eq!(
        PackedWeight::pack_owned(f32_weight.clone(), Packing::Rows8),
        Err(f32_weight)
    );
}

#[test]
fn gemm_rows_pack_values_by_panel() {
    for (m, k) in [(11, 3), (11, 35), (8, 32), (3, 16)] {
        let x: Vec<f32> = (0..m * k).map(|v| v as f32 + 1.0).collect();
        let xp = GemmRows::pack(&x, m, k);
        assert_eq!((xp.m(), xp.k()), (m, k));
        let panels = m.div_ceil(GEMM_PANEL);
        assert_eq!(xp.data().len(), panels * k * GEMM_PANEL);
        let mut slots: Vec<usize> = (0..k).map(|j| gemm_slot(j, k)).collect();
        // Pass 0 holds lanes 0, 4, 8, 12 of every chunk, then pass 1.
        if k >= 32 {
            assert_eq!(
                &slots[..5],
                &[0, (k - k % 16) / 4, k / 16 * 8, k / 16 * 12, 1]
            );
        }
        slots.sort_unstable();
        assert!(slots.iter().copied().eq(0..k), "a permutation");
        for p in 0..panels {
            for j in 0..k {
                for i in 0..GEMM_PANEL {
                    let row = p * GEMM_PANEL + i;
                    let expected = if row < m { x[row * k + j] } else { 0.0 };
                    let at = (p * k + gemm_slot(j, k)) * GEMM_PANEL + i;
                    assert_eq!(xp.data()[at], expected);
                }
            }
        }
    }
}

/// Activations whose scaled values land exactly on ties, plus zeros and
/// random values.
fn activations(len: usize, seed: u64) -> Vec<f32> {
    let mut x = random(len, seed, 3.0);
    if len >= 2 * QK {
        // Block 0: max 127 so the scale is 1 and halves are exact ties.
        for (j, v) in x[..QK].iter_mut().enumerate() {
            *v = j as f32 - 15.5;
        }
        x[0] = 127.0;
        // Block 1: all zeros (zero scale).
        x[QK..2 * QK].fill(0.0);
    }
    x
}

#[test]
fn quantization_matches_the_reference() {
    for t in tables() {
        for nb in [1, 2, 3, 7] {
            let x = activations(nb * QK, nb as u64);
            let mut got = vec![BlockQ8x::ZERO; nb];
            let mut expected = vec![BlockQ8x::ZERO; nb];
            (t.quantize8)(&x, &mut got);
            scalar::quantize8(&x, &mut expected);
            for (g, e) in got.iter().zip(&expected) {
                assert_eq!(g.d.to_bits(), e.d.to_bits(), "{} nb={nb}", t.isa);
                assert_eq!(g.qs, e.qs, "{} nb={nb}", t.isa);
                assert_eq!(g.sum, e.sum, "{} nb={nb}", t.isa);
            }
            let mut got = vec![BlockQ14x::ZERO; nb];
            let mut expected = vec![BlockQ14x::ZERO; nb];
            (t.quantize14)(&x, &mut got);
            scalar::quantize14(&x, &mut expected);
            for (g, e) in got.iter().zip(&expected) {
                assert_eq!(g.d.to_bits(), e.d.to_bits(), "{} nb={nb}", t.isa);
                assert_eq!(
                    (g.v, g.hi, g.lo, g.uhi, g.ulo),
                    (e.v, e.hi, e.lo, e.uhi, e.ulo),
                    "{} nb={nb}",
                    t.isa
                );
            }
        }
    }
}

#[test]
fn fourteen_bit_digits_recompose_the_values() {
    let x = activations(64 * QK, 9);
    let mut blocks = vec![BlockQ14x::ZERO; 64];
    scalar::quantize14(&x, &mut blocks);
    let mut largest = 0;
    for (b, xs) in blocks.iter().zip(x.as_chunks::<QK>().0) {
        for (j, &xj) in xs.iter().enumerate() {
            let v = i32::from(b.v[j]);
            let (hi, lo) = (i32::from(b.hi[j]), i32::from(b.lo[j]));
            let (uhi, ulo) = (i32::from(b.uhi[j]), i32::from(b.ulo[j]));
            assert_eq!(v, 128 * hi + lo);
            assert_eq!(v + 8192, 128 * uhi + ulo);
            assert!(v.abs() <= 8191 && (-64..=64).contains(&hi) && (-64..=63).contains(&lo));
            assert!((0..=127).contains(&uhi) && (0..=127).contains(&ulo));
            largest = largest.max(v.abs());
            // Half a step of error, plus the rounding of `x / d`.
            assert!((xj - b.d * v as f32).abs() <= b.d * 0.502);
        }
    }
    assert_eq!(largest, 8191);
    // Every 14-bit value has valid digits.
    for v in -8191..=8191 {
        let (hi, lo, uhi, ulo) = act::q14_digits(v);
        let (hi, lo, uhi, ulo) = (i32::from(hi), i32::from(lo), i32::from(uhi), i32::from(ulo));
        assert_eq!((128 * hi + lo, 128 * uhi + ulo - 8192), (v, v));
        assert!((0..=127).contains(&uhi) && (0..=127).contains(&ulo) && lo.abs() <= 64);
    }
}

#[test]
fn reference_quantization_rounds_half_to_even() {
    let mut x = [0f32; QK];
    x[0] = 127.0;
    x[1] = 2.5;
    x[2] = -3.5;
    x[3] = 0.5;
    x[4] = -126.5;
    let block = scalar::quantize8_block(&x);
    assert_eq!(block.d, 1.0);
    assert_eq!(&block.qs[..5], &[127, 2, -4, 0, -126]);
    assert_eq!(block.sum, 127 + 2 - 4 - 126);
}

/// `rows` random weight rows of `nb * QK` values in `format`.
fn blocks<B>(
    rows: usize,
    nb: usize,
    seed: u64,
    format: WeightFormat,
    unwrap: fn(WeightData) -> Option<Vec<B>>,
) -> Vec<B> {
    let w = random(rows * nb * QK, seed, 0.5);
    let data = webslm_core::quant::quantize_from_f32(&w, format).unwrap();
    unwrap(data).unwrap()
}

fn q8_0_blocks(rows: usize, nb: usize, seed: u64) -> Vec<BlockQ8_0> {
    blocks(rows, nb, seed, WeightFormat::Q8_0, |d| match d {
        WeightData::Q8_0(b) => Some(b),
        _ => None,
    })
}

fn q4_0_blocks(rows: usize, nb: usize, seed: u64) -> Vec<BlockQ4_0> {
    blocks(rows, nb, seed, WeightFormat::Q4_0, |d| match d {
        WeightData::Q4_0(b) => Some(b),
        _ => None,
    })
}

fn q4_1_blocks(rows: usize, nb: usize, seed: u64) -> Vec<BlockQ4_1> {
    blocks(rows, nb, seed, WeightFormat::Q4_1, |d| match d {
        WeightData::Q4_1(b) => Some(b),
        _ => None,
    })
}

fn q4_k_blocks(rows: usize, nb: usize, seed: u64) -> Vec<BlockQ4K> {
    blocks(rows, nb, seed, WeightFormat::Q4_K, |d| match d {
        WeightData::Q4_K(b) => Some(b),
        _ => None,
    })
}

fn q4_0_16_blocks(rows: usize, nb: usize, seed: u64) -> Vec<BlockQ4_0x16> {
    blocks(rows, nb, seed, WeightFormat::Q4_0_16, |d| match d {
        WeightData::Q4_0_16(b) => Some(b),
        _ => None,
    })
}

/// Runs `panel` and the scalar `reference` on the same blocks and compares
/// the bits.
fn assert_panel<B, A>(
    what: &str,
    panel: QuantPanel<B, A>,
    reference: QuantPanel<B, A>,
    (w, x, nb): (&[B], &[A], usize),
    outputs: usize,
) {
    let mut got = vec![f32::NAN; outputs];
    let mut expected = vec![f32::NAN; outputs];
    panel(w, x, nb, &mut got);
    reference(w, x, nb, &mut expected);
    assert!(expected.iter().all(|v| v.is_finite()), "{what}");
    assert_eq!(bits(&got), bits(&expected), "{what}");
}

#[test]
fn quantized_panels_are_bit_identical_to_the_reference() {
    for t in tables() {
        for nb in [1, 2, 3, 5, 18] {
            for rows in [1, 2, 3, 4, 5, 7, 9] {
                for m in [1, 2, 3, 5, 8] {
                    let seed = (nb * 100 + rows) as u64;
                    let x = activations(m * nb * QK, (nb * 10 + m) as u64);
                    let mut x8 = vec![BlockQ8x::ZERO; m * nb];
                    let mut x14 = vec![BlockQ14x::ZERO; m * nb];
                    scalar::quantize8(&x, &mut x8);
                    scalar::quantize14(&x, &mut x14);
                    let x16: Vec<BlockQ8x16> = x8.iter().map(BlockQ8x16::from_q8x).collect();
                    let what = |f: &str| format!("{f} {} nb={nb} rows={rows} m={m}", t.isa);
                    let n = rows * m;

                    let w = q8_0_blocks(rows, nb, seed);
                    assert_panel(&what("q8_0"), t.q8_0, scalar::q8_0_panel, (&w, &x14, nb), n);
                    let w = q4_0_blocks(rows, nb, seed);
                    assert_panel(&what("q4_0"), t.q4_0, scalar::q4_0_panel, (&w, &x8, nb), n);
                    let w = q4_1_blocks(rows, nb, seed);
                    assert_panel(&what("q4_1"), t.q4_1, scalar::q4_1_panel, (&w, &x8, nb), n);
                    let w = q4_0_16_blocks(rows, nb, seed);
                    let (f, r) = (t.q4_0_16, scalar::q4_0_16_panel);
                    assert_panel(&what("q4_0_16"), f, r, (&w, &x16, nb), n);
                }
            }
        }
    }
}

#[test]
fn q4_k_panels_are_bit_identical_to_the_reference() {
    let subs = QK_K / QK;
    for t in tables() {
        for nt in [1, 2, 3] {
            let nb = nt * subs;
            for rows in [1, 3, 4, 5, 9] {
                for m in [1, 2, 3, 5] {
                    let w = q4_k_blocks(rows, nb, (nb * 100 + rows) as u64);
                    let x = activations(m * nb * QK, (nb * 10 + m) as u64);
                    let mut x8 = vec![BlockQ8x::ZERO; m * nb];
                    scalar::quantize8(&x, &mut x8);
                    let what = format!("q4_k {} nb={nb} rows={rows} m={m}", t.isa);
                    assert_panel(&what, t.q4_k, scalar::q4_k_panel, (&w, &x8, nb), rows * m);
                }
            }
        }
    }
}

/// Weight blocks with every nibble at an extreme (0 or 15) against
/// activations at ±127: the largest partial sums any kernel forms.
#[test]
fn four_bit_panels_are_exact_at_the_extremes() {
    let nb = 3;
    let mut x8 = vec![BlockQ8x::ZERO; nb];
    for (b, block) in x8.iter_mut().enumerate() {
        block.d = 0.5 + b as f32;
        for (j, q) in block.qs.iter_mut().enumerate() {
            *q = if (j + b) % 3 == 0 { -127 } else { 127 };
        }
        block.sum = block.qs.iter().map(|&q| i32::from(q)).sum();
    }
    let x16: Vec<BlockQ8x16> = x8.iter().map(BlockQ8x16::from_q8x).collect();
    let nibble = |j: usize| if j.is_multiple_of(2) { 0x00 } else { 0xff };
    let rows = 5;
    let q4_1: Vec<BlockQ4_1> = (0..rows * nb)
        .map(|i| BlockQ4_1 {
            d: 0x3c00,
            m: 0xbc00,
            qs: std::array::from_fn(|j| nibble(i + j)),
        })
        .collect();
    let q4_0_16: Vec<BlockQ4_0x16> = (0..rows * nb * 2)
        .map(|i| BlockQ4_0x16 {
            d: 0x3800,
            qs: std::array::from_fn(|j| nibble(i + j / 3)),
        })
        .collect();
    for t in tables() {
        let what = |f: &str| format!("{f} {} extremes", t.isa);
        let n = rows;
        assert_panel(
            &what("q4_1"),
            t.q4_1,
            scalar::q4_1_panel,
            (&q4_1, &x8, nb),
            n,
        );
        let (f, r) = (t.q4_0_16, scalar::q4_0_16_panel);
        assert_panel(&what("q4_0_16"), f, r, (&q4_0_16, &x16, nb), n);
    }
}

/// The reordered activations of `Q4_0_16` give the integer dot products of
/// the weights and activations in their natural order.
#[test]
fn q4_0_16_activation_layout_matches_the_natural_order() {
    let nb = 7;
    let w = q4_0_16_blocks(1, nb, 5);
    let x = activations(nb * QK, 6);
    let mut x8 = vec![BlockQ8x::ZERO; nb];
    scalar::quantize8(&x, &mut x8);
    for (b, xb) in x8.iter().enumerate() {
        let x16 = BlockQ8x16::from_q8x(xb);
        assert_eq!(x16.d.to_bits(), xb.d.to_bits());
        for h in 0..2 {
            let wb = &w[2 * b + h];
            let mut natural = 0i32;
            let mut sum = 0i32;
            for i in 0..16 {
                let q = if i < 8 {
                    i32::from(wb.qs[i] & 0x0f)
                } else {
                    i32::from(wb.qs[i - 8] >> 4)
                } - 8;
                let v = i32::from(xb.qs[16 * h + i]);
                natural += q * v;
                sum += v;
            }
            assert_eq!(
                scalar::isum_q4_0_16(wb, &x16, h),
                natural,
                "block {b} half {h}"
            );
            assert_eq!(x16.off[h], -8 * sum);
        }
    }
}

#[test]
fn quantized_dot_stays_within_the_activation_rounding_bound() {
    // Exact weights (dequantized) against exact activations: the only error
    // left is the rounding of the activations, at most half a step per
    // value (8 bits for Q4_0, 14 bits for Q8_0).
    let (nb, rows, m) = (8, 5, 3);
    let k = nb * QK;
    let w = random(rows * k, 42, 0.5);
    let x = random(m * k, 43, 2.0);
    for (format, steps) in [
        (WeightFormat::Q8_0, 8191.0),
        (WeightFormat::Q4_0, 127.0),
        (WeightFormat::Q4_1, 127.0),
        (WeightFormat::Q4_0_16, 127.0),
    ] {
        let host = HostWeight::from_f32(rows, k, &w, format).unwrap();
        let deq = host.dequantize();
        let y = matmul(&scalar::KERNELS, &x, m, &host);
        for i in 0..m {
            for r in 0..rows {
                let (xr, wr) = (&x[i * k..(i + 1) * k], &deq[r * k..(r + 1) * k]);
                let exact: f64 = xr
                    .iter()
                    .zip(wr)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let bound: f64 = xr
                    .as_chunks::<QK>()
                    .0
                    .iter()
                    .zip(wr.as_chunks::<QK>().0)
                    .map(|(xb, wb)| {
                        let amax = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
                        f64::from(amax) / (2.0 * steps)
                            * wb.iter().map(|v| f64::from(v.abs())).sum::<f64>()
                    })
                    .sum();
                // Affine formats add two products per block, whose
                // roundings can exceed the result's.
                let slack = if format == WeightFormat::Q4_1 {
                    1e-4
                } else {
                    1e-5
                };
                let err = (f64::from(y[i * rows + r]) - exact).abs();
                assert!(
                    err <= bound * 1.001 + slack,
                    "{format}: error {err} > bound {bound}"
                );
            }
        }
    }
}

/// The matmul driver with every table, every format, decode and prefill:
/// bit-identical to the scalar table where the table is unfused or the
/// format is block-quantized (integer panels); rows of 96 values store
/// Q4_K as Q4_1, rows of 512 as two super-blocks.
#[test]
fn matmul_matches_the_scalar_table() {
    for (n, k) in [(37, 96), (13, 512)] {
        let w = random(n * k, 7, 0.5);
        for format in WeightFormat::ALL {
            let host = HostWeight::from_f32(n, k, &w, format).unwrap();
            matmul_cases(&host, format, k);
        }
    }
}

fn matmul_cases(host: &HostWeight, format: WeightFormat, k: usize) {
    {
        for m in [1, 2, 3, 5, 9, 17] {
            let x = random(m * k, 11 + m as u64, 1.0);
            let expected = matmul(&scalar::KERNELS, &x, m, host);
            for t in tables() {
                let got = matmul(t, &x, m, host);
                let what = format!("{format} k={k} m={m}");
                if format.is_block_quantized() {
                    assert_eq!(bits(&got), bits(&expected), "{} {what}", t.isa);
                } else {
                    check_f32(t, &what, &got, &expected);
                }
            }
        }
    }
}

/// With f32 activations, every format gives exactly what the same table
/// gives on f32 weights holding the dequantized values (so deterministic
/// tables are bit-identical to the scalar one, fused tables close to it),
/// for decode, prefill, odd row counts and rows long enough to tile.
#[test]
fn f32_activation_matmul_is_the_f32_matmul_of_the_dequantized_weights() {
    for (n, k) in [(37, 96), (13, 512), (5, 32)] {
        let w = random(n * k, 8, 0.5);
        for format in WeightFormat::ALL {
            let host = HostWeight::from_f32(n, k, &w, format).unwrap();
            let f32_host =
                HostWeight::from_f32(n, k, &host.dequantize(), WeightFormat::F32).unwrap();
            for m in [1, 2, 3, 5, 9] {
                let x = activations(m * k, 21 + m as u64);
                let what = format!("{format} k={k} m={m}");
                let scalar = matmul_with(&scalar::KERNELS, Activations::F32, &x, m, &host);
                for t in tables() {
                    let got = matmul_with(t, Activations::F32, &x, m, &host);
                    let on_f32 = matmul(t, &x, m, &f32_host);
                    assert_eq!(bits(&got), bits(&on_f32), "{} {what} against f32", t.isa);
                    check_f32(t, &what, &got, &scalar);
                }
            }
        }
    }
}

/// The `Q8_0` panel against f32 activations (weights dequantized in
/// registers) is the same table's f32 panel on the dequantized weights, bit
/// for bit, for every tile shape.
#[test]
fn q8_0_f32_panels_are_the_f32_panel_on_dequantized_weights() {
    for t in tables() {
        for nb in [1, 2, 3, 18] {
            let k = nb * QK;
            for rows in [1, 2, 3, 5] {
                let w = q8_0_blocks(rows, nb, (nb * 13 + rows) as u64);
                let deq: Vec<f32> = w
                    .iter()
                    .flat_map(|b| {
                        let mut out = [0f32; QK];
                        b.dequantize(&mut out);
                        out
                    })
                    .collect();
                for m in [1, 2, 3, 4, 7] {
                    let x = activations(m * k, (k * 7 + m) as u64);
                    let mut got = vec![f32::NAN; rows * m];
                    let mut expected = vec![f32::NAN; rows * m];
                    (t.q8_0_f32)(&w, &x, k, &mut got);
                    (t.f32_panel)(&deq, &x, k, &mut expected);
                    let what = format!("{} q8_0_f32 k={k} rows={rows} m={m}", t.isa);
                    assert_eq!(bits(&got), bits(&expected), "{what}");
                    let mut reference = vec![f32::NAN; rows * m];
                    scalar::q8_0_f32_panel(&w, &x, k, &mut reference);
                    check_f32(t, &what, &got, &reference);
                }
            }
        }
    }
}

/// The quantized default is unchanged by the new entry point, and f32
/// activations change the result of quantized formats only.
#[test]
fn activations_only_change_block_quantized_formats() {
    let (n, k, m) = (9, 64, 3);
    let w = random(n * k, 9, 0.5);
    let x = random(m * k, 10, 1.0);
    for t in tables() {
        for format in WeightFormat::ALL {
            let host = HostWeight::from_f32(n, k, &w, format).unwrap();
            let quantized = matmul_with(t, Activations::Quantized, &x, m, &host);
            assert_eq!(bits(&quantized), bits(&matmul(t, &x, m, &host)));
            let f32 = matmul_with(t, Activations::F32, &x, m, &host);
            assert_eq!(
                bits(&quantized) == bits(&f32),
                !format.is_block_quantized(),
                "{} {format}",
                t.isa
            );
        }
    }
}

#[test]
fn sum_squares_is_exact_on_small_integers() {
    let x: Vec<f32> = (0..37).map(|i| i as f32 - 18.0).collect();
    let expected: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    assert_eq!(sum_squares(&x), expected);
    assert_eq!(sum_squares(&[]), 0.0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn matmul_is_bit_identical_for_any_thread_count() {
    // Enough rows that the split really happens (several chunks per
    // thread), an odd row count, and both decode and prefill.
    let (n, k) = (1037, 256);
    let w = random(n * k, 7, 0.5);
    for t in tables() {
        for format in WeightFormat::ALL {
            let host = HostWeight::from_f32(n, k, &w, format).unwrap();
            for (m, activations) in [1, 2, 7]
                .into_iter()
                .flat_map(|m| [(m, Activations::Quantized), (m, Activations::F32)])
            {
                let x = random(m * k, 11 + m as u64, 1.0);
                let run = |threads: usize| {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    bits(&pool.install(|| matmul_with(t, activations, &x, m, &host)))
                };
                let single = run(1);
                for threads in [2, 3, 8] {
                    assert_eq!(
                        run(threads),
                        single,
                        "{} {format} ({activations} activations), m = {m}, {threads} threads",
                        t.isa
                    );
                }
            }
        }
    }
}

/// Packed weights, with every table and both layouts: bit-identical to the
/// scalar table on the weights before packing, for decode and prefill, row
/// counts that leave the last panel partial, odd activation counts (the
/// last pair padded) and the tiles' remainders.
#[test]
fn packed_matmul_matches_the_plain_scalar_matmul() {
    for format in [
        WeightFormat::Q4_0,
        WeightFormat::Q8_0,
        WeightFormat::Q4_0_16,
    ] {
        for (n, k) in [
            (1, 32),
            (3, 64),
            (4, 96),
            (5, 32),
            (9, 160),
            (13, 64),
            (21, 96),
            // Several cache groups of panels per chunk, rows in several
            // chunks of blocks.
            (203, 2048),
            (21, 8192),
        ] {
            let w = random(n * k, (n * k) as u64, 0.5);
            let host = HostWeight::from_f32(n, k, &w, format).unwrap();
            for packing in [Packing::Rows4, Packing::Rows8] {
                let packed = PackedWeight::pack(&host, packing).unwrap();
                for m in [1, 2, 3, 4, 5, 7, 8, 9, 10] {
                    let x = activations(m * k, (31 * m + k) as u64);
                    let expected = matmul(&scalar::KERNELS, &x, m, &host);
                    for t in tables() {
                        let got = matmul_packed(t, Activations::Quantized, &x, m, &packed);
                        assert_eq!(
                            bits(&got),
                            bits(&expected),
                            "{} {format} {packing:?} n={n} k={k} m={m}",
                            t.isa
                        );
                        // f32 activations: the same table's f32 path.
                        let got = matmul_packed(t, Activations::F32, &x, m, &packed);
                        let plain = matmul_with(t, Activations::F32, &x, m, &host);
                        assert_eq!(bits(&got), bits(&plain), "{} f32 {format}", t.isa);
                    }
                }
            }
        }
    }
}

/// Packed panels at the extremes of their integer ranges: nibbles 0 and
/// 15, bytes ±127, against 8-bit activations at ±127 and 14-bit ones at
/// ±8191.
#[test]
fn packed_panels_are_exact_at_the_extremes() {
    let (n, nb) = (11, 4);
    let k = nb * QK;
    let q4: Vec<BlockQ4_0> = (0..n * nb)
        .map(|i| BlockQ4_0 {
            d: 0x3c00,
            qs: std::array::from_fn(|j| if (i + j) % 2 == 0 { 0x00 } else { 0xff }),
        })
        .collect();
    let q8: Vec<BlockQ8_0> = (0..n * nb)
        .map(|i| BlockQ8_0 {
            d: 0x3c00,
            qs: std::array::from_fn(|j| if (i + j) % 3 == 0 { -127 } else { 127 }),
        })
        .collect();
    // Activations whose blocks quantize to ±127 / ±8191 everywhere.
    let x: Vec<f32> = (0..5 * k)
        .map(|i| if (i / 3) % 2 == 0 { 2.0 } else { -2.0 })
        .collect();
    for (data, what) in [
        (WeightData::Q4_0(q4), "q4_0"),
        (WeightData::Q8_0(q8), "q8_0"),
    ] {
        let host = HostWeight {
            rows: n,
            cols: k,
            data,
        };
        for m in [1, 2, 5] {
            let x = &x[..m * k];
            let expected = matmul(&scalar::KERNELS, x, m, &host);
            for packing in [Packing::Rows4, Packing::Rows8] {
                let packed = PackedWeight::pack(&host, packing).unwrap();
                for t in tables() {
                    let got = matmul_packed(t, Activations::Quantized, x, m, &packed);
                    let what = format!("{} {what} {packing:?} m={m}", t.isa);
                    assert_eq!(bits(&got), bits(&expected), "{what}");
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn packed_matmul_is_bit_identical_for_any_thread_count() {
    let (n, k) = (1037, 256);
    let w = random(n * k, 7, 0.5);
    for t in tables() {
        let Some(packing) = t.packing else { continue };
        for format in [
            WeightFormat::Q4_0,
            WeightFormat::Q8_0,
            WeightFormat::Q4_0_16,
        ] {
            let host = HostWeight::from_f32(n, k, &w, format).unwrap();
            let packed = PackedWeight::pack(&host, packing).unwrap();
            for m in [1, 2, 7] {
                let x = random(m * k, 11 + m as u64, 1.0);
                let product = || matmul_packed(t, Activations::Quantized, &x, m, &packed);
                let run = |threads: usize| {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    bits(&pool.install(product))
                };
                let single = run(1);
                // The crate's own pool.
                assert_eq!(bits(&product()), single);
                for threads in [2, 3, 8] {
                    let what = format!("{} {format} m={m} {threads} threads", t.isa);
                    assert_eq!(run(threads), single, "{what}");
                }
            }
        }
    }
}

/// The portable `exp` stays within 2 ulp of libm's `expf` over the range
/// models use, and handles the ends of the range and NaN.
#[test]
fn exp_is_within_two_ulp_of_libm() {
    let ulps = |a: f32, b: f32| (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs();
    let mut x = -87.0f32;
    while x < 88.0 {
        let (got, expected) = (exp(x), libm::expf(x));
        assert!(
            ulps(got, expected) <= 2,
            "exp({x}) = {got}, libm {expected}"
        );
        x += 0.001_37;
    }
    for x in [0.0f32, -0.0, 1.0, -1.0, 1e-8, -1e-8, 0.5, 20.0, -20.0] {
        assert!(ulps(exp(x), libm::expf(x)) <= 2, "{x}");
    }
    assert_eq!(exp(0.0), 1.0);
    assert_eq!(exp(-100.0), 0.0);
    assert_eq!(exp(f32::NEG_INFINITY), 0.0);
    assert_eq!(exp(100.0), f32::INFINITY);
    assert!(exp(f32::NAN).is_nan());
}

/// Both portable GELUs against f64 references over the range models use,
/// with the bounds their documentation states, and their special values.
#[test]
fn gelu_stays_within_its_bounds() {
    // `0.5 x erfc(-x / √2)`, the same function as `0.5 x (1 + erf(x / √2))`
    // without its cancellation for negative `x`.
    let gelu_erf64 = |x: f64| 0.5 * x * libm::erfc(-x / std::f64::consts::SQRT_2);
    // `x σ(2u)`, the same function as `0.5 x (1 + tanh(u))` without its
    // cancellation for negative `x`.
    let gelu_tanh64 = |x: f64| {
        let u = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
        x / (1.0 + (-2.0 * u).exp())
    };
    let (mut gelu_max, mut tanh_max, mut tanh_abs) = (0f64, 0f64, 0f64);
    let mut x = -12.0f32;
    while x < 12.0 {
        let x64 = f64::from(x);
        let g = gelu_erf64(x64);
        gelu_max = gelu_max.max((f64::from(gelu_erf(x)) - g).abs() / (1.0 + x64.abs()));
        // Relative where the result is not vanishingly small, absolute
        // (scaled like the erf GELU's) everywhere.
        let g = gelu_tanh64(x64);
        let err = (f64::from(gelu_tanh(x)) - g).abs();
        tanh_abs = tanh_abs.max(err / (1.0 + x64.abs()));
        if x >= -3.0 {
            tanh_max = tanh_max.max(err / g.abs().max(f64::MIN_POSITIVE));
        }
        x += 0.000_37;
    }
    eprintln!("gelu erf {gelu_max:e}, gelu tanh {tanh_abs:e} (relative from -3: {tanh_max:e})");
    assert!(gelu_max <= 1e-7, "gelu erf: {gelu_max:e}");
    assert!(tanh_abs <= 1e-7, "gelu tanh: {tanh_abs:e}");
    assert!(tanh_max <= 1e-6, "gelu tanh, relative: {tanh_max:e}");
    for f in [gelu_erf, gelu_tanh] {
        assert_eq!(f(0.0), 0.0);
        assert_eq!(f(f32::INFINITY), f32::INFINITY);
        assert_eq!(f(-30.0), 0.0);
        assert_eq!(f(30.0), 30.0);
        assert!(f(f32::NAN).is_nan());
    }
}
