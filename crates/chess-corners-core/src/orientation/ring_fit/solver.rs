//! Gauss-Newton solver body and small linear algebra for the ring fit.

use super::TwoAxisFit;
use super::TANH_BETA;
use core::f32::consts::{PI, TAU};

/// Maximum Gauss-Newton iterations in the two-axis fit.
const GN_MAX_ITERS: usize = 6;

/// Cap on angular step per Gauss-Newton iteration (radians). Prevents
/// runaway updates near pathological configurations.
const GN_MAX_ANGLE_STEP: f32 = 0.5;

/// Convergence threshold on angular updates (radians).
const GN_TOL: f32 = 1e-4;

/// Run the Gauss-Newton solver from the supplied initial parameters.
///
/// This is the body of the baseline fit, factored out so other
/// variants (structure-tensor seeding, robust grid seeding, etc.) can
/// reuse the exact same numerical machinery while supplying their own
/// seed.
///
/// `centered_var` is the sample variance, used only to size the
/// fallback `degenerate_fit` return when `amp_seed` is too small.
pub(super) fn fit_with_seed(
    samples: &[f32; 16],
    ring_phi: &[f32; 16],
    theta1_seed: f32,
    theta2_seed: f32,
    amp_seed: f32,
    mu_seed: f32,
    centered_var: f32,
) -> TwoAxisFit {
    let mut mu = mu_seed;
    let mut amp = amp_seed;
    let mut theta1 = theta1_seed;
    let mut theta2 = theta2_seed;

    if !amp.is_finite() || amp.abs() < 1e-4 || centered_var < 1e-6 {
        return degenerate_fit(centered_var);
    }

    // Trig hoist: ring-phi sin/cos depend only on the (fixed) ring
    // geometry, not on the iterating GN parameters.
    let mut sphi = [0.0f32; 16];
    let mut cphi = [0.0f32; 16];
    for i in 0..16 {
        let (s, c) = ring_phi[i].sin_cos();
        sphi[i] = s;
        cphi[i] = c;
    }

    let mut jtj: [[f32; 4]; 4];
    let mut ssr: f32;
    let mut iter = 0usize;

    loop {
        jtj = [[0f32; 4]; 4];
        let mut jtr = [0f32; 4];
        ssr = 0.0;

        let (s_t1, c_t1) = theta1.sin_cos();
        let (s_t2, c_t2) = theta2.sin_cos();

        for i in 0..16 {
            let s1a = sphi[i] * c_t1 - cphi[i] * s_t1;
            let c1a = cphi[i] * c_t1 + sphi[i] * s_t1;
            let s2a = sphi[i] * c_t2 - cphi[i] * s_t2;
            let c2a = cphi[i] * c_t2 + sphi[i] * s_t2;

            let h1 = (TANH_BETA * s1a).tanh();
            let h2 = (TANH_BETA * s2a).tanh();
            let sech2_1 = 1.0 - h1 * h1;
            let sech2_2 = 1.0 - h2 * h2;

            let pred = mu + amp * h1 * h2;
            let r = samples[i] - pred;
            ssr += r * r;

            let j = [
                1.0,
                h1 * h2,
                -amp * sech2_1 * TANH_BETA * c1a * h2,
                -amp * h1 * sech2_2 * TANH_BETA * c2a,
            ];

            for k in 0..4 {
                jtr[k] += j[k] * r;
                for l in 0..4 {
                    jtj[k][l] += j[k] * j[l];
                }
            }
        }

        if iter >= GN_MAX_ITERS {
            break;
        }

        let delta = match solve_linear(&jtj, &jtr) {
            Some(d) => d,
            None => break,
        };

        let mut d = delta;
        if d[2].abs() > GN_MAX_ANGLE_STEP {
            d[2] = d[2].signum() * GN_MAX_ANGLE_STEP;
        }
        if d[3].abs() > GN_MAX_ANGLE_STEP {
            d[3] = d[3].signum() * GN_MAX_ANGLE_STEP;
        }

        if d[2].abs() < GN_TOL && d[3].abs() < GN_TOL && d[1].abs() < 1e-4 {
            break;
        }

        mu += d[0];
        amp += d[1];
        theta1 += d[2];
        theta2 += d[3];
        iter += 1;
    }

    let [se1, se2] = std_errors(&jtj, ssr / 12.0);
    let rms = (ssr / 16.0).sqrt();

    let (theta1_c, theta2_c, amp_c, swapped) = canonicalize(theta1, theta2, amp);
    let _ = mu;
    // Canonicalisation may exchange the two axes; the standard errors
    // follow their axis.
    let (se1, se2) = if swapped { (se2, se1) } else { (se1, se2) };

    TwoAxisFit {
        amp: amp_c,
        theta1: theta1_c,
        theta2: theta2_c,
        fit_std_error_theta1: se1,
        fit_std_error_theta2: se2,
        rms,
    }
}

/// Residual-scaled least-squares standard errors of the two axis angles,
/// `sqrt([(JᵀJ)⁻¹]θθ · residual_var)`, from the normal matrix `jtj` of a fit
/// whose parameters 2 and 3 are `θ₁` and `θ₂`. `residual_var` is the
/// residual sum of squares over the degrees of freedom. Shared by the ring
/// and the disk fit so both report the same quantity.
///
/// Returns `π` for both axes when `JᵀJ` is singular, and caps each value
/// at `π`.
pub(crate) fn std_errors<const N: usize>(jtj: &[[f32; N]; N], residual_var: f32) -> [f32; 2] {
    // Only the θθ diagonal of the inverse is needed: solve for its two
    // columns instead of inverting the whole matrix.
    let column = |k: usize| {
        let mut unit = [0.0; N];
        unit[k] = 1.0;
        solve_linear(jtj, &unit).map(|c| (residual_var * c[k].max(0.0)).sqrt().min(PI))
    };
    match (column(2), column(3)) {
        (Some(se1), Some(se2)) => [se1, se2],
        _ => [PI, PI],
    }
}

/// Fallback result for flat / no-contrast inputs.
pub(crate) fn degenerate_fit(centered_var: f32) -> TwoAxisFit {
    TwoAxisFit {
        amp: 0.0,
        theta1: 0.0,
        theta2: core::f32::consts::FRAC_PI_2,
        fit_std_error_theta1: PI,
        fit_std_error_theta2: PI,
        rms: centered_var.max(0.0).sqrt(),
    }
}

/// Canonicalize `(θ₁, θ₂, A)` into the convention documented on
/// [`crate::CornerDescriptor`]. Returns `(θ₁, θ₂, |A|, swapped)`, where
/// `swapped` says that the returned `θ₁` is the line of the input `θ₂`:
/// * `θ₁ ∈ [0, π)`
/// * `θ₂ ∈ (θ₁, θ₁ + π) ⊂ [0, 2π)`
/// * the sector `(θ₁, θ₂)` (CCW) is a dark sector of the corner.
///
/// Both [`super::fit_ring`] and the full-disk estimator
/// (`crate::orientation::disk_fit::fit`) route their raw `(θ₁, θ₂, A)`
/// through this function, so the public [`crate::AxisFitResult`]
/// observes the same convention regardless of which
/// [`crate::OrientationMethod`] produced it.
///
/// # Implementation notes
///
/// The intensity model `μ + A·tanh(sin(φ−θ₁))·tanh(sin(φ−θ₂))` admits
/// three model-preserving symmetries:
/// * Symmetric shift `(θ₁, θ₂) ↦ (θ₁ + π, θ₂ + π)` — both `tanh` factors
///   flip sign, the product is unchanged.
/// * Single-axis flip with amplitude flip
///   `(θ₁, θ₂, A) ↦ (θ₁ + π, θ₂, −A)` — one `tanh` factor flips sign,
///   `A` flips, the product is unchanged.
/// * Swap `(θ₁, θ₂) ↔ (θ₂, θ₁)` — multiplication commutes.
///
/// To put the input on the canonical branch we (1) make `A` non-negative
/// via the single-axis-flip symmetry, then (2) ensure the CCW sector
/// `(θ₁, θ₂)` is the *short* one (`diff < π`). The short-sector step uses
/// the `(θ₁, θ₂) ↔ (θ₂, θ₁)` swap rather than a single-axis flip:
/// swapping is a no-op on the model, while shifting `θ₁` by `π` without
/// also flipping `A` *does* change the model and would mislabel the dark
/// sector for the antipodal branch. Finally `θ₁` is folded into `[0, π)`
/// via the symmetric-shift symmetry.
pub(crate) fn canonicalize(theta1: f32, theta2: f32, amp: f32) -> (f32, f32, f32, bool) {
    let mut t1 = wrap_to_tau(theta1);
    let mut t2 = wrap_to_tau(theta2);
    let mut a = amp;

    if a < 0.0 {
        t1 = wrap_to_tau(t1 + PI);
        a = -a;
    }

    let mut diff = (t2 - t1).rem_euclid(TAU);
    // INVARIANT: when the CCW arc `(t1, t2)` is the *long* one, swap the
    // axes so the canonical pair always describes the short arc. Swapping
    // is the only model-preserving way to do this. Earlier revisions
    // shifted `t1` by `π` here without flipping `A`, which silently
    // re-labels which of the two dark/bright sectors is canonical and
    // produced antipodal-flipped axes for inputs equivalent to the
    // ring fit's canonical seed but with `(t1, t2)` arriving in
    // descending order — see `crate::orientation::tests::
    // canonical_axes_match_across_methods`.
    let swapped = diff >= PI;
    if swapped {
        core::mem::swap(&mut t1, &mut t2);
        diff = (t2 - t1).rem_euclid(TAU);
    }

    t1 = t1.rem_euclid(PI);
    t2 = t1 + diff;

    (t1, t2, a, swapped)
}

#[inline]
fn wrap_to_tau(mut x: f32) -> f32 {
    x = x.rem_euclid(TAU);
    if !x.is_finite() {
        return 0.0;
    }
    x
}

/// Solve the linear system `a x = b` with partial pivoting.
pub(crate) fn solve_linear<const N: usize>(a: &[[f32; N]; N], b: &[f32; N]) -> Option<[f32; N]> {
    let mut m = *a;
    let mut x = *b;
    for i in 0..N {
        let mut max_row = i;
        for k in (i + 1)..N {
            if m[k][i].abs() > m[max_row][i].abs() {
                max_row = k;
            }
        }
        m.swap(i, max_row);
        x.swap(i, max_row);
        let pivot = m[i][i];
        if !pivot.is_finite() || pivot.abs() < 1e-20 {
            return None;
        }
        let inv_pivot = 1.0 / pivot;
        for v in &mut m[i] {
            *v *= inv_pivot;
        }
        x[i] *= inv_pivot;
        let (pivot_row, pivot_x) = (m[i], x[i]);
        for (k, row) in m.iter_mut().enumerate() {
            let f = row[i];
            if k == i || f == 0.0 {
                continue;
            }
            for (rv, &pv) in row.iter_mut().zip(pivot_row.iter()) {
                *rv -= f * pv;
            }
            x[k] -= f * pivot_x;
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::chess::ring::ring_offsets;
    use crate::orientation::descriptor::ring_angles;
    use crate::orientation::reference_std_errors;

    /// When canonicalisation exchanges the two axes, each standard error
    /// stays with its axis.
    #[test]
    fn std_errors_follow_their_axis_through_canonicalisation() {
        let phi = ring_angles(ring_offsets(5));
        let (t1, t2) = (20f32.to_radians(), 85f32.to_radians());
        let h = |p: f32, t: f32| (TANH_BETA * (p - t).sin()).tanh();
        let mut samples = [0.0f32; 16];
        for (i, s) in samples.iter_mut().enumerate() {
            let noise = ((i as f32 * 2.399).sin() * 4.0).round();
            *s = 120.0 + 70.0 * h(phi[i], t1) * h(phi[i], t2) + noise;
        }
        let mean = samples.iter().sum::<f32>() / 16.0;
        let var = samples.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 16.0;

        // Seeded with the axes in the other order, the fit converges to the
        // same model with θ₁ and θ₂ exchanged, which canonicalisation swaps.
        let fit = fit_with_seed(&samples, &phi, t2, t1, 70.0, mean, var);
        assert!((fit.theta1 - t1).abs() < 0.05, "fit {fit:?}");

        let (a, b) = (fit.theta1 as f64, fit.theta2 as f64);
        let beta = TANH_BETA as f64;
        let model: Vec<[f64; 3]> = phi
            .iter()
            .map(|&p| {
                let p = p as f64;
                let (h1, h2) = ((beta * (p - a).sin()).tanh(), (beta * (p - b).sin()).tanh());
                [
                    h1 * h2,
                    -(1.0 - h1 * h1) * beta * (p - a).cos() * h2,
                    -h1 * (1.0 - h2 * h2) * beta * (p - b).cos(),
                ]
            })
            .collect();
        let y: Vec<f64> = samples.iter().map(|&v| v as f64).collect();
        let reference = reference_std_errors(&model, &y);
        assert!(
            (reference[0] - reference[1]).abs() > 0.05 * reference[0],
            "the two axes must differ for this check: {reference:?}"
        );
        for (got, want) in [fit.fit_std_error_theta1, fit.fit_std_error_theta2]
            .into_iter()
            .zip(reference)
        {
            assert!(
                (got as f64 - want).abs() <= 0.01 * want,
                "got {got}, reference {want} (fit {fit:?})"
            );
        }
    }
}
