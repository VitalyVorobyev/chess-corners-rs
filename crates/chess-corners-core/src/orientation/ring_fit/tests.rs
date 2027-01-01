//! Parity and accuracy of the ring fit on synthetic ring samples.

use super::{canonicalize, fit_ring, RING_TRIG, TANH_BETA};
use crate::detect::chess::ring::RING;
use crate::orientation::{fit_axes_at_point, reference_std_errors};
use crate::{ImageView, OrientationMethod};
use core::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Angle of each ring sample.
pub(super) fn ring_angles() -> [f32; 16] {
    RING.map(|(dx, dy)| f64::from(dy).atan2(f64::from(dx)) as f32)
}

/// The table holds the angles of the ring, within one unit in the last place
/// of the largest angle.
#[test]
fn ring_trig_is_that_of_the_ring() {
    const ULP: f64 = 2.4e-7;
    for (i, &(dx, dy)) in RING.iter().enumerate() {
        let phi = f64::from(dy).atan2(f64::from(dx));
        let wrap = |d: f64| {
            (d + 9.0 * std::f64::consts::PI) % std::f64::consts::TAU - std::f64::consts::PI
        };
        let angle = |sin: f32, cos: f32| f64::from(sin).atan2(f64::from(cos));
        let single = wrap(angle(RING_TRIG.sin[i], RING_TRIG.cos[i]) - phi);
        let double = wrap(angle(RING_TRIG.sin2[i], RING_TRIG.cos2[i]) - 2.0 * phi);
        assert!(
            single.abs() < ULP && double.abs() < 2.0 * ULP,
            "sample {i}: {single}, {double}"
        );
        let norm = |sin: f32, cos: f32| f64::from(sin).hypot(f64::from(cos));
        assert!((norm(RING_TRIG.sin[i], RING_TRIG.cos[i]) - 1.0).abs() < ULP);
        assert!((norm(RING_TRIG.sin2[i], RING_TRIG.cos2[i]) - 1.0).abs() < ULP);
    }
}

fn eval_model(phi: f32, mu: f32, amp: f32, theta1: f32, theta2: f32) -> f32 {
    let h1 = (TANH_BETA * (phi - theta1).sin()).tanh();
    let h2 = (TANH_BETA * (phi - theta2).sin()).tanh();
    mu + amp * h1 * h2
}

fn synthetic_ring(mu: f32, amp: f32, theta1: f32, theta2: f32) -> [f32; 16] {
    let phi = ring_angles();
    let mut samples = [0.0f32; 16];
    for i in 0..16 {
        samples[i] = eval_model(phi[i], mu, amp, theta1, theta2);
    }
    samples
}

/// Smallest signed angular distance between `a` and `b` modulo π.
fn angle_err_mod_pi(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(PI);
    d.min(PI - d)
}

/// Max angular error between two unordered axis pairs (accounts for
/// the canonicaliser potentially swapping which axis lands in theta1).
fn axis_pair_err(fit_t1: f32, fit_t2: f32, gt_t1: f32, gt_t2: f32) -> f32 {
    let opt_a = angle_err_mod_pi(fit_t1, gt_t1).max(angle_err_mod_pi(fit_t2, gt_t2));
    let opt_b = angle_err_mod_pi(fit_t1, gt_t2).max(angle_err_mod_pi(fit_t2, gt_t1));
    opt_a.min(opt_b)
}

/// Per-axis tolerance for parity assertions (radians / gray levels).
const PARITY_TOL: f32 = 5e-3;

// -----------------------------------------------------------------------
// Parity / accuracy tests
// -----------------------------------------------------------------------

#[test]
fn ring_fit_axis_aligned_corner() {
    let samples = synthetic_ring(128.0, 80.0, PI * 0.25, PI * 0.75);
    let fit = fit_ring(&samples);

    assert!(fit.theta1 >= 0.0 && fit.theta1 < PI);
    assert!(fit.theta2 > fit.theta1 && fit.theta2 < fit.theta1 + PI);

    let err1 = ((fit.theta1 - PI * 0.25).abs()).min((fit.theta1 - (PI * 0.25 + PI)).abs());
    let err2 = ((fit.theta2 - PI * 0.75).abs()).min((fit.theta2 - (PI * 0.75 + PI)).abs());
    assert!(err1 < 1e-2, "theta1 err {err1}");
    assert!(err2 < 1e-2, "theta2 err {err2}");
    assert!(fit.amp > 60.0, "amp {}", fit.amp);
    assert!(fit.rms < 1e-2, "rms {}", fit.rms);
    assert!(fit.fit_std_error_theta1 < 5e-2);
    assert!(fit.fit_std_error_theta2 < 5e-2);
}

#[test]
fn ring_fit_non_orthogonal_corner() {
    let t1 = 30f32.to_radians();
    let t2 = 100f32.to_radians();
    let samples = synthetic_ring(120.0, 60.0, t1, t2);
    let fit = fit_ring(&samples);

    let fold = |x: f32, target: f32| -> f32 {
        let d = (x - target).abs();
        d.min(PI - d).min((x - target - PI).abs())
    };
    let err1 = fold(fit.theta1, t1);
    let err2 = fold(fit.theta2, t2);
    assert!(err1 < 0.05, "theta1 {} vs {t1}, err {err1}", fit.theta1);
    assert!(err2 < 0.05, "theta2 {} vs {t2}, err {err2}", fit.theta2);
}

#[test]
fn ring_fit_robust_seed_recovers_extreme_skew_trace() {
    // Synthetic corner with axes 30° apart, sampled at the detected
    // image-frame center (21.815319, 20.875401). The legacy
    // 2nd-harmonic-only seed converged to the wrong basin by ~62° on
    // this trace even though the 16 bilinear samples contain the correct
    // two-axis model.
    let samples = [
        0.485009_f32,
        0.230703,
        0.0,
        0.203177,
        11.4078,
        139.206,
        230.952,
        128.866,
        14.6169,
        0.32334,
        1.58913,
        0.713731,
        10.256,
        129.307,
        107.935,
        8.76894,
    ];
    let gt_t1 = 20.765984_f32.to_radians();
    let gt_t2 = 57.899868_f32.to_radians();

    let fit = fit_ring(&samples);

    let err = axis_pair_err(fit.theta1, fit.theta2, gt_t1, gt_t2);
    assert!(
        err < 8.0_f32.to_radians(),
        "axis err {} deg for fit {:?}",
        err.to_degrees(),
        fit
    );
    assert!(fit.rms < 35.0, "rms {}", fit.rms);
}

#[test]
fn ring_fit_polarity_swap_on_sign_flip() {
    let t1 = 0.3f32;
    let t2 = 0.3 + FRAC_PI_2;
    let s_pos = synthetic_ring(128.0, 80.0, t1, t2);
    let s_neg = synthetic_ring(128.0, -80.0, t1, t2);

    let fit_pos = fit_ring(&s_pos);
    let fit_neg = fit_ring(&s_neg);

    let mod_pi = |x: f32| x.rem_euclid(PI);
    let pos_lines = [mod_pi(fit_pos.theta1), mod_pi(fit_pos.theta2)];
    let neg_lines = [mod_pi(fit_neg.theta1), mod_pi(fit_neg.theta2)];
    let pair_err = |a: &[f32; 2], b: &[f32; 2]| -> f32 {
        let d = |x: f32, y: f32| {
            let e = (x - y).abs();
            e.min(PI - e)
        };
        let opt1 = d(a[0], b[0]).max(d(a[1], b[1]));
        let opt2 = d(a[0], b[1]).max(d(a[1], b[0]));
        opt1.min(opt2)
    };
    assert!(
        pair_err(&pos_lines, &neg_lines) < 0.02,
        "lines mismatch: pos={pos_lines:?}, neg={neg_lines:?}"
    );
    assert!(fit_pos.amp > 0.0 && fit_neg.amp > 0.0);
}

#[test]
fn ring_fit_canonicalization_invariants() {
    let cases: &[(f32, f32, f32)] = &[
        (10.0, FRAC_PI_2, 0.1),
        (10.0, FRAC_PI_2, 0.1 + 3.0 * PI),
        (-10.0, FRAC_PI_2, 0.1),
        (10.0, FRAC_PI_2 + PI, 0.1),
        (5.0, -FRAC_PI_4, 0.1),
    ];
    for &(amp, skew, offset) in cases {
        let samples = synthetic_ring(128.0, amp, offset, offset + skew);
        let fit = fit_ring(&samples);
        assert!(
            (0.0..PI + 1e-6).contains(&fit.theta1),
            "theta1 {} out of [0, π)",
            fit.theta1
        );
        assert!(
            fit.theta2 > fit.theta1 && fit.theta2 < fit.theta1 + PI + 1e-6,
            "theta2 {} not in (theta1={}, theta1+π)",
            fit.theta2,
            fit.theta1
        );
        assert!(fit.amp >= 0.0, "amp {} negative", fit.amp);
    }
}

#[test]
fn ring_fit_image_input_matches_sample_input() {
    let mu = 128.0f32;
    let amp = 80.0f32;
    let t1 = PI * 0.25;
    let t2 = PI * 0.75;
    let samples = synthetic_ring(mu, amp, t1, t2);

    let w = 41usize;
    let h = 41usize;
    let cx = 20i32;
    let cy = 20i32;
    let mut img = vec![0u8; w * h];
    for (i, &(dx, dy)) in RING.iter().enumerate() {
        let px = (cx + dx) as usize;
        let py = (cy + dy) as usize;
        let q = samples[i].round().clamp(0.0, 255.0) as u8;
        img[py * w + px] = q;
    }

    let from_samples = fit_ring(&samples);
    let view = ImageView::from_u8_slice(w, h, &img).expect("view dims match buffer");
    let from_image = fit_axes_at_point(view, cx as f32, cy as f32, OrientationMethod::RingFit);

    assert!((from_samples.theta1 - from_image.theta1).abs() < 1e-2);
    assert!((from_samples.theta2 - from_image.theta2).abs() < 1e-2);
    assert!(from_image.amp > 0.0);
}

// -----------------------------------------------------------------------
// Perf-parity assertions (tight 5 mrad tolerance)
// -----------------------------------------------------------------------

#[test]
fn parity_clean_orthogonal_corner() {
    let (mu, amp) = (128.0_f32, 80.0_f32);
    let t1 = PI * 0.25;
    let t2 = PI * 0.75;
    let samples = synthetic_ring(mu, amp, t1, t2);
    let fit = fit_ring(&samples);

    let err = axis_pair_err(fit.theta1, fit.theta2, t1, t2);
    assert!(err < PARITY_TOL, "axis err {err}");
    assert!(
        (fit.amp - amp).abs() < PARITY_TOL,
        "amp {} expected {}",
        fit.amp,
        amp
    );
    assert!(fit.rms < PARITY_TOL, "rms {}", fit.rms);
    assert!(fit.fit_std_error_theta1 < PARITY_TOL);
    assert!(fit.fit_std_error_theta2 < PARITY_TOL);
}

#[test]
fn parity_projective_skew_30_100() {
    let t1 = 30f32.to_radians();
    let t2 = 100f32.to_radians();
    let (mu, amp) = (120.0_f32, 60.0_f32);
    let samples = synthetic_ring(mu, amp, t1, t2);
    let fit = fit_ring(&samples);

    let err = axis_pair_err(fit.theta1, fit.theta2, t1, t2);
    assert!(err < PARITY_TOL, "axis err {err}");
    assert!(
        (fit.amp - amp).abs() < PARITY_TOL,
        "amp {} expected {}",
        fit.amp,
        amp
    );
    assert!(fit.rms < PARITY_TOL, "rms {}", fit.rms);
    assert!(fit.fit_std_error_theta1 < PARITY_TOL);
    assert!(fit.fit_std_error_theta2 < PARITY_TOL);
}

#[test]
fn parity_noisy_sharp_corner() {
    let (mu, amp) = (128.0_f32, 80.0_f32);
    let t1 = PI * 0.25;
    let t2 = PI * 0.75;
    let mut samples = synthetic_ring(mu, amp, t1, t2);
    let noise = [
        1.5_f32, -1.7, 2.1, -0.9, 0.4, -1.1, 1.8, -2.0, 0.7, 1.2, -0.8, -1.6, 0.3, 1.9, -0.5, -1.3,
    ];
    for i in 0..16 {
        samples[i] += noise[i];
    }

    let fit = fit_ring(&samples);

    let err = axis_pair_err(fit.theta1, fit.theta2, t1, t2);
    assert!(err < PARITY_TOL, "axis err {err}");
    assert!(
        (fit.amp - amp).abs() < 2.0,
        "amp {} expected {} ± 2",
        fit.amp,
        amp
    );
    assert!(fit.fit_std_error_theta1.is_finite() && fit.fit_std_error_theta1 < 0.05);
    assert!(fit.fit_std_error_theta2.is_finite() && fit.fit_std_error_theta2 < 0.05);
    assert!(fit.rms.is_finite() && fit.rms > 0.0);
}

#[test]
fn parity_low_contrast_corner() {
    let (mu, amp) = (96.0_f32, 5.0_f32);
    let t1 = 0.4_f32;
    let t2 = 0.4 + FRAC_PI_2;
    let samples = synthetic_ring(mu, amp, t1, t2);
    let fit = fit_ring(&samples);

    let err = axis_pair_err(fit.theta1, fit.theta2, t1, t2);
    assert!(err < PARITY_TOL, "axis err {err}");
    assert!(
        (fit.amp - amp).abs() < PARITY_TOL,
        "amp {} expected {}",
        fit.amp,
        amp
    );
    assert!(fit.rms < PARITY_TOL, "rms {}", fit.rms);
    assert!(fit.fit_std_error_theta1 < PARITY_TOL);
    assert!(fit.fit_std_error_theta2 < PARITY_TOL);
}

// -----------------------------------------------------------------------
// Fit standard error
// -----------------------------------------------------------------------

/// Reference `sqrt([(JᵀJ)⁻¹]θθ · SSR / (N − 4))` in f64 at the reported
/// axes, with `μ` and `A` re-solved by linear least squares there.
fn reference_ring_std_errors(samples: &[f32; 16], phi: &[f32; 16], t1: f32, t2: f32) -> [f64; 2] {
    let (t1, t2, beta) = (t1 as f64, t2 as f64, TANH_BETA as f64);
    let mut h = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); 16];
    for i in 0..16 {
        let p = phi[i] as f64;
        h[i] = (
            (beta * (p - t1).sin()).tanh(),
            (beta * (p - t2).sin()).tanh(),
            (p - t1).cos(),
            (p - t2).cos(),
        );
    }
    // Per sample: q and its derivatives in θ₁ and θ₂.
    let model: Vec<[f64; 3]> = h
        .iter()
        .map(|&(h1, h2, c1, c2)| {
            [
                h1 * h2,
                -(1.0 - h1 * h1) * beta * c1 * h2,
                -h1 * (1.0 - h2 * h2) * beta * c2,
            ]
        })
        .collect();
    let y: Vec<f64> = samples.iter().map(|&v| v as f64).collect();
    reference_std_errors(&model, &y)
}

#[test]
fn ring_fit_std_error_matches_reference_formula() {
    let phi = ring_angles();
    // Board rotations × axis separations (the axis-swap branch of
    // canonicalisation is covered in `ring_fit::solver`).
    let cases = (0..12).flat_map(|r| {
        [60.0f32, 75.0, 90.0, 110.0].map(move |sep| (r as f32 * 15.0, r as f32 * 15.0 + sep))
    });
    for (k, (t1, t2)) in cases.enumerate() {
        let (t1, t2) = (t1.to_radians(), t2.to_radians());
        let mut samples = [0.0f32; 16];
        for (i, s) in samples.iter_mut().enumerate() {
            // Deterministic pseudo-noise of a few gray levels.
            let noise = ((i as f32 * 2.399 + k as f32 * 0.7).sin() * 4.0).round();
            *s = eval_model(phi[i], 120.0, 70.0, t1, t2) + noise;
        }
        let fit = fit_ring(&samples);
        let reference = reference_ring_std_errors(&samples, &phi, fit.theta1, fit.theta2);
        for (got, want) in [fit.fit_std_error_theta1, fit.fit_std_error_theta2]
            .into_iter()
            .zip(reference)
        {
            assert!(
                (got as f64 - want).abs() <= 0.01 * want + 1e-6,
                "case {k}: got {got}, reference {want} (fit {fit:?})"
            );
        }
    }
}

/// A flat ring carries no information: orthogonal axes with an error of π.
#[test]
fn a_flat_ring_is_degenerate() {
    let fit = fit_ring(&[77.0; 16]);
    assert_eq!([fit.amp, fit.theta1, fit.theta2], [0.0, 0.0, FRAC_PI_2]);
    assert!((fit.fit_std_error_theta1 - PI).abs() < 1e-6);
    assert!((fit.fit_std_error_theta2 - PI).abs() < 1e-6);
    assert!(fit.rms < PARITY_TOL, "rms {}", fit.rms);
}

#[test]
fn canonicalization_enforces_invariants() {
    let cases = [
        (0.1f32, 0.1 + FRAC_PI_2, 10.0),
        (0.1 + 3.0 * PI, 0.1 + 3.0 * PI + FRAC_PI_2, 10.0),
        (0.1, 0.1 + FRAC_PI_2, -10.0),
        (0.1, 0.1 + FRAC_PI_2 + PI, 10.0),
        (0.1, 0.1 - FRAC_PI_4, 5.0),
    ];
    for (t1, t2, a) in cases {
        let (c1, c2, ca, _) = canonicalize(t1, t2, a);
        assert!((0.0..PI + 1e-6).contains(&c1), "theta1 {c1}");
        assert!(c2 > c1 && c2 < c1 + PI + 1e-6, "theta2 {c2} vs {c1}");
        assert!(ca >= 0.0, "amp {ca}");
    }
}

/// Simple LCG-based deterministic pseudo-noise generator.
fn lcg_noise(seed: u64, n: usize, sigma: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut acc = 0.0f32;
        for _ in 0..6 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            acc += u;
        }
        out.push(sigma * acc / 6f32.sqrt());
    }
    out
}

#[test]
fn fit_std_error_grows_with_noise() {
    let t1 = FRAC_PI_4;
    let t2 = 3.0 * FRAC_PI_4;

    let clean_samples = synthetic_ring(128.0, 80.0, t1, t2);
    let clean_fit = fit_ring(&clean_samples);

    let mut noisy_samples = clean_samples;
    for (i, n) in lcg_noise(42, 16, 5.0).iter().enumerate() {
        noisy_samples[i] += *n;
    }
    let noisy_fit = fit_ring(&noisy_samples);

    assert!(clean_fit.fit_std_error_theta1 < 5e-2);
    assert!(clean_fit.fit_std_error_theta2 < 5e-2);
    assert!(noisy_fit.fit_std_error_theta1 > clean_fit.fit_std_error_theta1);
    assert!(noisy_fit.fit_std_error_theta2 > clean_fit.fit_std_error_theta2);
    assert!(noisy_fit.fit_std_error_theta1.is_finite());
    assert!(noisy_fit.fit_std_error_theta2.is_finite());
    assert!(noisy_fit.rms > clean_fit.rms);
}
