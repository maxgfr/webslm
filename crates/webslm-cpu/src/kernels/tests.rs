//! Every kernel table against the scalar reference, on random shapes with
//! odd sizes and tails.

use webslm_core::quant::{BlockQ4_0, BlockQ8_0, QK};
use webslm_core::{HostWeight, WeightFormat};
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
                    check_f32(
                        t,
                        &format!("f32 panel k={k} rows={rows} m={m}"),
                        &got,
                        &expected,
                    );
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

fn quantized_weights(rows: usize, nb: usize, seed: u64) -> (Vec<BlockQ8_0>, Vec<BlockQ4_0>) {
    let w = random(rows * nb * QK, seed, 0.5);
    let q8 = match webslm_core::quant::quantize_from_f32(&w, WeightFormat::Q8_0).unwrap() {
        webslm_core::WeightData::Q8_0(b) => b,
        _ => unreachable!(),
    };
    let q4 = match webslm_core::quant::quantize_from_f32(&w, WeightFormat::Q4_0).unwrap() {
        webslm_core::WeightData::Q4_0(b) => b,
        _ => unreachable!(),
    };
    (q8, q4)
}

#[test]
fn quantized_panels_are_bit_identical_to_the_reference() {
    for t in tables() {
        for nb in [1, 2, 3, 5, 18] {
            for rows in [1, 2, 3, 4, 5, 7, 9] {
                for m in [1, 2, 3, 5, 8] {
                    let (q8, q4) = quantized_weights(rows, nb, (nb * 100 + rows) as u64);
                    let x = activations(m * nb * QK, (nb * 10 + m) as u64);
                    let mut x8 = vec![BlockQ8x::ZERO; m * nb];
                    let mut x14 = vec![BlockQ14x::ZERO; m * nb];
                    scalar::quantize8(&x, &mut x8);
                    scalar::quantize14(&x, &mut x14);
                    let what = format!("{} nb={nb} rows={rows} m={m}", t.isa);

                    let mut got = vec![f32::NAN; rows * m];
                    let mut expected = vec![f32::NAN; rows * m];
                    (t.q8_0)(&q8, &x14, nb, &mut got);
                    scalar::q8_0_panel(&q8, &x14, nb, &mut expected);
                    assert_eq!(bits(&got), bits(&expected), "q8_0 {what}");

                    got.fill(f32::NAN);
                    (t.q4_0)(&q4, &x8, nb, &mut got);
                    scalar::q4_0_panel(&q4, &x8, nb, &mut expected);
                    assert_eq!(bits(&got), bits(&expected), "q4_0 {what}");
                }
            }
        }
    }
}

#[test]
fn quantized_dot_stays_within_the_activation_rounding_bound() {
    // Exact weights (dequantized) against exact activations: the only error
    // left is the rounding of the activations, at most half a step per
    // value (8 bits for Q4_0, 14 bits for Q8_0).
    let (nb, rows, m) = (6, 5, 3);
    let k = nb * QK;
    let w = random(rows * k, 42, 0.5);
    let x = random(m * k, 43, 2.0);
    for (format, steps) in [(WeightFormat::Q8_0, 8191.0), (WeightFormat::Q4_0, 127.0)] {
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
                let err = (f64::from(y[i * rows + r]) - exact).abs();
                assert!(
                    err <= bound * 1.001 + 1e-5,
                    "{format}: error {err} > bound {bound}"
                );
            }
        }
    }
}

/// The matmul driver with every table, every format, decode and prefill:
/// bit-identical to the scalar table where the table is unfused or the
/// format has an integer panel (Q8_0, Q4_0); the other 4-bit formats are
/// expanded to f32 rows and follow the f32 panel.
#[test]
fn matmul_matches_the_scalar_table() {
    let (n, k) = (37, 96);
    let w = random(n * k, 7, 0.5);
    for format in WeightFormat::ALL {
        let host = HostWeight::from_f32(n, k, &w, format).unwrap();
        for m in [1, 2, 5] {
            let x = random(m * k, 11 + m as u64, 1.0);
            let expected = matmul(&scalar::KERNELS, &x, m, &host);
            for t in tables() {
                let got = matmul(t, &x, m, &host);
                let what = format!("{format} m={m}");
                if matches!(format, WeightFormat::Q8_0 | WeightFormat::Q4_0) {
                    assert_eq!(bits(&got), bits(&expected), "{} {what}", t.isa);
                } else {
                    check_f32(t, &what, &got, &expected);
                }
            }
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
            for m in [1, 2, 7] {
                let x = random(m * k, 11 + m as u64, 1.0);
                let run = |threads: usize| {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    bits(&pool.install(|| matmul(t, &x, m, &host)))
                };
                let single = run(1);
                for threads in [2, 3, 8] {
                    assert_eq!(
                        run(threads),
                        single,
                        "{} {format}, m = {m}, {threads} threads",
                        t.isa
                    );
                }
            }
        }
    }
}
