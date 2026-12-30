//! Full-disk two-axis orientation estimator.
//!
//! Fits the image of a blurred corner to all pixels within a few pixels of
//! the detected position. Three effects move the edges of real corners
//! away from the lines through the corner, and turn a fit that ignores
//! them:
//!
//! - **Clipping.** In an overexposed image the bright squares are cut off
//!   at 255, so the mid-gray contour lies inside the dark squares. A
//!   clipped pixel only says that the scene is at least that bright: it
//!   leaves the fit while the model predicts a value beyond the limit.
//! - **Edge offset.** Print gain and tone curves shift every edge toward
//!   the dark or toward the bright squares. The offset is a parameter.
//! - **Blur of a skewed corner.** The blur is Gaussian, so the corner is a
//!   bivariate normal integral with correlation `cos(θ₁ − θ₂)`, not a
//!   product of two edge profiles.
//!
//! With `a`, `b` the distances of a pixel to the two axes in units of the
//! blur, the model is
//!
//! ```text
//! I = μ + A·q(a, b; ρ) − D·2(φ(a) + φ(b))
//! q = h(a)h(b) + 4φ(a)φ(b)·(ρ + ρ²ab/2 + ρ³(a²−1)(b²−1)/6)
//! ```
//!
//! where `h(x) = erf(x/√2)`, `φ` is the normal density and `D` the edge
//! offset. A damped Gauss-Newton solve finds `μ, A, θ₁, θ₂`, the blur and
//! `D`. It starts from the second and fourth angular harmonics of the disk.
//!
//! The first disk is small enough for squares of 5 px. The fit is then
//! repeated on a larger disk, and that result is used if the model still
//! describes the pixels, i.e. if the disk does not reach other corners.

use super::ring_fit::{self, solve_linear, std_errors, TwoAxisFit};
use crate::imageview::ImageView;
use core::f32::consts::FRAC_1_SQRT_2;

/// Radii of the two disks, px.
const INNER_RADIUS: f32 = 5.5;
const OUTER_RADIUS: f32 = 8.0;

/// The larger disk is used while its residual stays below
/// `OUTER_RMS_RATIO · rms + OUTER_RMS_SLACK` of the smaller one (gray
/// levels) and its amplitude above `OUTER_MIN_AMP_RATIO` of the other.
const OUTER_RMS_RATIO: f32 = 1.15;
const OUTER_RMS_SLACK: f32 = 0.5;
const OUTER_MIN_AMP_RATIO: f32 = 0.6;

const MAX_ITERS: usize = 8;
/// Convergence threshold on the angular updates (radians).
const ANGLE_TOL: f32 = 5e-3;
/// Cap on the angular step of one iteration (radians).
const MAX_ANGLE_STEP: f32 = 0.3;
/// Relative Levenberg damping of the normal matrix.
const DAMPING: f32 = 1e-3;

/// Weak prior on the blur (px), and its admissible range.
const BLUR_PRIOR: f32 = 0.8;
const BLUR_PRIOR_SD: f32 = 0.4;
const BLUR_RANGE: (f32, f32) = (0.28, 3.5);
/// Standard deviation of the zero-mean prior on the edge offset, relative
/// to the amplitude and the blur.
const OFFSET_PRIOR_SD: f32 = 0.5;
/// Variance floor used to weigh the priors on noise-free images.
const VARIANCE_FLOOR: f32 = 0.3;
/// With fewer gray pixels than this in the disk (weighted), clipped pixels
/// count as gray: an image of pure black and white has no other evidence.
const MIN_GRAY_PIXELS: f32 = 2.0 * PARAMS as f32;
/// Bound on `|cos(θ₁ − θ₂)|`: the axes stay at least 14° apart.
const MAX_CORRELATION: f32 = 0.97;

/// Pixels are processed in lanes that the compiler can vectorize.
const LANE: usize = 8;
type Lane = [f32; LANE];
/// A disk of radius 8.5 (the outer disk with its soft rim) covers at most
/// 256 pixels.
const MAX_LANES: usize = 32;

/// Parameters `μ, A, θ₁, θ₂, blur, D`. [`std_errors`] expects the angles in
/// slots 2 and 3.
const PARAMS: usize = 6;

/// Pixels of the support disk, relative to its centre.
struct Disk {
    lanes: usize,
    dx: [Lane; MAX_LANES],
    dy: [Lane; MAX_LANES],
    value: [Lane; MAX_LANES],
    /// Square root of the weight: 1 inside, falling to 0 over the last pixel.
    weight: [Lane; MAX_LANES],
    /// `+1` for a pixel at 255, `-1` at 0, `0` otherwise.
    clip: [Lane; MAX_LANES],
}

#[derive(Clone, Copy)]
struct Params {
    mu: f32,
    amp: f32,
    theta1: f32,
    theta2: f32,
    blur: f32,
    offset: f32,
}

#[derive(Clone, Copy)]
struct Fit {
    params: Params,
    rms: f32,
    std_errors: [f32; 2],
}

/// Fit both axes to the pixels around `(cx, cy)` of a zero-origin `view`.
pub(crate) fn fit(view: ImageView<'_>, cx: f32, cy: f32) -> TwoAxisFit {
    let Some(inner) = Disk::extract(view, cx, cy, INNER_RADIUS).and_then(|disk| {
        let start = disk.seed()?;
        disk.refine(start)
    }) else {
        return ring_fit::degenerate_fit(0.0);
    };
    let outer = Disk::extract(view, cx, cy, OUTER_RADIUS)
        .and_then(|disk| disk.refine(inner.params))
        .filter(|outer| {
            outer.rms < OUTER_RMS_RATIO * inner.rms + OUTER_RMS_SLACK
                && outer.params.amp.abs() > OUTER_MIN_AMP_RATIO * inner.params.amp.abs()
        });
    let Fit {
        params,
        rms,
        std_errors: [se1, se2],
    } = outer.unwrap_or(inner);
    let (theta1, theta2, amp, swapped) =
        ring_fit::canonicalize(params.theta1, params.theta2, params.amp);
    let (se1, se2) = if swapped { (se2, se1) } else { (se1, se2) };
    TwoAxisFit {
        amp,
        theta1,
        theta2,
        fit_std_error_theta1: se1,
        fit_std_error_theta2: se2,
        rms,
    }
}

impl Disk {
    /// Collect the pixels within `radius` of the centre. Pixels outside the
    /// image are left out. Returns `None` when the centre is outside.
    fn extract(view: ImageView<'_>, cx: f32, cy: f32, radius: f32) -> Option<Self> {
        let (w, h) = (view.width, view.height);
        let inside = |c: f32, n: usize| c >= 0.0 && c <= n as f32 - 1.0;
        if !inside(cx, w) || !inside(cy, h) {
            return None;
        }
        let zero = [[0.0; LANE]; MAX_LANES];
        let mut disk = Self {
            lanes: 0,
            dx: zero,
            dy: zero,
            value: zero,
            weight: zero,
            clip: zero,
        };
        let rim = radius + 0.5;
        let span = |c: f32, half: f32, n: usize| {
            let lo = (c - half).ceil().max(0.0) as usize;
            let hi = ((c + half).floor().max(0.0) as usize).min(n - 1);
            lo..(hi + 1).max(lo)
        };
        let (mut n, mut gray) = (0, 0.0);
        for y in span(cy, rim, h) {
            let dy = y as f32 - cy;
            let columns = span(cx, (rim * rim - dy * dy).max(0.0).sqrt(), w);
            let row = &view.data[y * w..][columns.clone()];
            for (x, &v) in columns.zip(row) {
                if n == MAX_LANES * LANE {
                    break;
                }
                let (k, i) = (n / LANE, n % LANE);
                let dx = x as f32 - cx;
                disk.dx[k][i] = dx;
                disk.dy[k][i] = dy;
                disk.value[k][i] = f32::from(v);
                disk.weight[k][i] = (rim - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0).sqrt();
                disk.clip[k][i] = f32::from(u8::from(v == 255)) - f32::from(u8::from(v == 0));
                if disk.clip[k][i] == 0.0 {
                    gray += disk.weight[k][i] * disk.weight[k][i];
                }
                n += 1;
            }
        }
        if gray < MIN_GRAY_PIXELS {
            disk.clip = zero;
        }
        disk.lanes = n.div_ceil(LANE);
        Some(disk)
    }

    /// Start from the angular harmonics of the disk. For two crossing lines
    /// with a dark arc of width `Δ` centred at `c`, the second harmonic is
    /// `−sin Δ·e^{2ic}` and the fourth `−sin Δ·cos Δ·e^{4ic}` up to a common
    /// factor, so together they give both `c` and `Δ`.
    fn seed(&self) -> Option<Params> {
        let mut sums = [[0.0f32; LANE]; 2];
        for k in 0..self.lanes {
            for i in 0..LANE {
                let w = self.weight[k][i] * self.weight[k][i];
                sums[0][i] += w;
                sums[1][i] += w * self.value[k][i];
            }
        }
        let [total, weighted] = sums.map(|s| s.iter().sum::<f32>());
        let mean = weighted / total;

        let mut sums = [[0.0f32; LANE]; 4];
        for k in 0..self.lanes {
            for i in 0..LANE {
                let (x, y) = (self.dx[k][i], self.dy[k][i]);
                let r2 = x * x + y * y;
                let inv = 1.0 / (r2 + 1e-6);
                let (c, s) = ((x * x - y * y) * inv, 2.0 * x * y * inv);
                // The centre pixels have no useful direction.
                let used = f32::from(u8::from(r2 > 2.0));
                let v = (self.value[k][i] - mean) * self.weight[k][i] * used;
                sums[0][i] += v * c;
                sums[1][i] += v * s;
                sums[2][i] += v * (c * c - s * s);
                sums[3][i] += v * 2.0 * c * s;
            }
        }
        let [c2, s2, c4, s4] = sums.map(|s| s.iter().sum::<f32>());
        let magnitude = (c2 * c2 + s2 * s2).sqrt();
        if magnitude < 1e-3 {
            return None;
        }
        let (uc, us) = (c2 / magnitude, s2 / magnitude);
        let cos_arc = -(c4 * (uc * uc - us * us) + s4 * 2.0 * uc * us) / magnitude;
        let half_arc = 0.5 * cos_arc.clamp(-0.9, 0.9).acos();
        let centre = 0.5 * (-s2).atan2(-c2);
        let (theta1, theta2) = (centre - half_arc, centre + half_arc);

        // μ and A by linear regression on the unskewed corner.
        let (s1, c1) = theta1.sin_cos();
        let (s2, c2) = theta2.sin_cos();
        let inv = FRAC_1_SQRT_2 / BLUR_PRIOR;
        let mut sums = [[0.0f32; LANE]; 3];
        for k in 0..self.lanes {
            for i in 0..LANE {
                let (x, y) = (self.dx[k][i], self.dy[k][i]);
                let q = edge((c1 * y - s1 * x) * inv).0 * edge((c2 * y - s2 * x) * inv).0;
                let w = self.weight[k][i] * self.weight[k][i];
                sums[0][i] += w * q;
                sums[1][i] += w * q * q;
                sums[2][i] += w * q * (self.value[k][i] - mean);
            }
        }
        let [q, qq, qv] = sums.map(|s| s.iter().sum::<f32>());
        let amp = qv / (qq - q * q / total).max(1e-6);
        Some(Params {
            mu: mean - amp * q / total,
            amp,
            theta1,
            theta2,
            blur: BLUR_PRIOR,
            offset: 0.0,
        })
    }

    /// Damped Gauss-Newton solve from `p`. Returns `None` when too few
    /// unclipped pixels are left or the solve diverges.
    fn refine(&self, mut p: Params) -> Option<Fit> {
        let amp_scale = p.amp.abs().max(1.0);
        let mut converged = false;
        for iter in 0..=MAX_ITERS {
            let Normal { jtj, jtr, ssr } = self.normal_equations(&p);
            let weight = jtj[0][0];
            let dof = weight - PARAMS as f32;
            if dof < 1.0 || !ssr.is_finite() {
                return None;
            }
            let variance = ssr / dof;
            if converged || iter == MAX_ITERS {
                return Some(Fit {
                    params: p,
                    rms: (ssr / weight).sqrt(),
                    std_errors: std_errors(&jtj, variance),
                });
            }

            let (mut lhs, mut rhs) = (jtj, jtr);
            let variance = variance + VARIANCE_FLOOR;
            let blur_information = variance / (BLUR_PRIOR_SD * BLUR_PRIOR_SD);
            lhs[4][4] += blur_information;
            rhs[4] -= (p.blur - BLUR_PRIOR) * blur_information;
            let offset_information = variance / (OFFSET_PRIOR_SD * amp_scale).powi(2);
            lhs[5][5] += offset_information;
            rhs[5] -= p.offset * offset_information;
            for (i, row) in lhs.iter_mut().enumerate() {
                row[i] *= 1.0 + DAMPING;
            }
            let step = solve_linear(&lhs, &rhs)?;
            converged = step[2].abs().max(step[3].abs()) < ANGLE_TOL;
            p.mu += step[0];
            p.amp += step[1];
            p.theta1 += step[2].clamp(-MAX_ANGLE_STEP, MAX_ANGLE_STEP);
            p.theta2 += step[3].clamp(-MAX_ANGLE_STEP, MAX_ANGLE_STEP);
            p.blur = (p.blur + step[4])
                .clamp(0.6 * p.blur, 1.6 * p.blur)
                .clamp(BLUR_RANGE.0, BLUR_RANGE.1);
            p.offset += step[5];
        }
        None
    }

    /// Accumulate `JᵀJ`, `Jᵀr` and the residual sum of squares at `p`.
    fn normal_equations(&self, p: &Params) -> Normal {
        let (s1, c1) = p.theta1.sin_cos();
        let (s2, c2) = p.theta2.sin_cos();
        let inv = 1.0 / p.blur;
        let rho = (c1 * c2 + s1 * s2).clamp(-MAX_CORRELATION, MAX_CORRELATION);
        let sin = s1 * c2 - c1 * s2;
        let norm = 1.0 / (1.0 - rho * rho).sqrt();
        let (rho2, rho3) = (rho * rho / 2.0, rho * rho * rho / 6.0);
        let (mu, amp, offset) = (p.mu, p.amp, p.offset);

        let mut columns = [[[0.0f32; LANE]; MAX_LANES]; PARAMS + 1];
        for k in 0..self.lanes {
            let (dx, dy, value) = (&self.dx[k], &self.dy[k], &self.value[k]);
            let (weight, clip) = (&self.weight[k], &self.clip[k]);

            // Distance to each axis (a, b) and position along it (la, lb),
            // in units of the blur, and each distance given the other.
            let zero = [0.0f32; LANE];
            let (mut a, mut b, mut la, mut lb) = (zero, zero, zero, zero);
            let (mut b_a, mut a_b) = (zero, zero);
            for i in 0..LANE {
                a[i] = (c1 * dy[i] - s1 * dx[i]) * inv;
                b[i] = (c2 * dy[i] - s2 * dx[i]) * inv;
                la[i] = (c1 * dx[i] + s1 * dy[i]) * inv;
                lb[i] = (c2 * dx[i] + s2 * dy[i]) * inv;
                b_a[i] = (b[i] - rho * a[i]) * norm;
                a_b[i] = (a[i] - rho * b[i]) * norm;
            }
            let (ha, pa) = edge_lane(&a);
            let (hb, pb) = edge_lane(&b);
            let (hb_a, pb_a) = edge_lane(&b_a);
            let (ha_b, _) = edge_lane(&a_b);

            let (mut q, mut e, mut r, mut w) = (zero, zero, zero, zero);
            for i in 0..LANE {
                let skew =
                    rho + rho2 * a[i] * b[i] + rho3 * (a[i] * a[i] - 1.0) * (b[i] * b[i] - 1.0);
                q[i] = ha[i] * hb[i] + 4.0 * pa[i] * pb[i] * skew;
                e[i] = -2.0 * (pa[i] + pb[i]);
                r[i] = mu + amp * q[i] + offset * e[i];
            }
            for i in 0..LANE {
                // Positive when a clipped pixel is predicted beyond its limit.
                let limit = 255.0 * clip[i].max(0.0);
                let beyond = clip[i] * (r[i] - limit);
                w[i] = weight[i] * f32::from(u8::from(beyond <= 0.0));
            }
            for i in 0..LANE {
                // Partial derivatives of the model by a, b and ρ.
                let da = 2.0 * pa[i] * (amp * hb_a[i] + offset * a[i]);
                let db = 2.0 * pb[i] * (amp * ha_b[i] + offset * b[i]);
                let dr = 4.0 * amp * pa[i] * pb_a[i] * norm * sin;
                columns[0][k][i] = w[i];
                columns[1][k][i] = w[i] * q[i];
                columns[2][k][i] = w[i] * (-da * la[i] - dr);
                columns[3][k][i] = w[i] * (-db * lb[i] + dr);
                columns[4][k][i] = -w[i] * inv * (da * a[i] + db * b[i]);
                columns[5][k][i] = w[i] * e[i];
                columns[6][k][i] = w[i] * (value[i] - r[i]);
            }
        }

        let columns = columns.each_ref().map(|c| &c[..self.lanes]);
        let residual = columns[PARAMS];
        let mut normal = Normal {
            jtj: [[0.0; PARAMS]; PARAMS],
            jtr: [0.0; PARAMS],
            ssr: dot(residual, residual),
        };
        for i in 0..PARAMS {
            for j in i..PARAMS {
                let v = dot(columns[i], columns[j]);
                normal.jtj[i][j] = v;
                normal.jtj[j][i] = v;
            }
            normal.jtr[i] = dot(columns[i], residual);
        }
        normal
    }
}

struct Normal {
    jtj: [[f32; PARAMS]; PARAMS],
    jtr: [f32; PARAMS],
    ssr: f32,
}

#[inline(always)]
fn dot(a: &[Lane], b: &[Lane]) -> f32 {
    let mut acc = [0.0f32; LANE];
    for (x, y) in a.iter().zip(b) {
        for i in 0..LANE {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum()
}

/// `erf(t)` and the standard normal density at `t·√2`, from one rational
/// approximation and its derivative (Abramowitz & Stegun 7.1.27, absolute
/// error of `erf` below 5e-4).
#[inline(always)]
fn edge(t: f32) -> (f32, f32) {
    let x = t.abs();
    let p = 1.0 + x * (0.278_393 + x * (0.230_389 + x * (0.000_972 + x * 0.078_108)));
    let dp = 0.278_393 + x * (0.460_778 + x * (0.002_916 + x * 0.312_432));
    let inv = 1.0 / p;
    let inv2 = inv * inv;
    let inv4 = inv2 * inv2;
    // d/dx of erf(x/√2)/2 is the density.
    (
        (1.0 - inv4).copysign(t),
        2.0 * FRAC_1_SQRT_2 * dp * inv4 * inv,
    )
}

/// `h(x) = erf(x/√2)` and the standard normal density `φ(x)` per element.
#[inline(always)]
fn edge_lane(x: &Lane) -> (Lane, Lane) {
    let (mut h, mut d) = ([0.0f32; LANE], [0.0f32; LANE]);
    for i in 0..LANE {
        (h[i], d[i]) = edge(x[i] * FRAC_1_SQRT_2);
    }
    (h, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    type Edit = fn(&mut Params, f32);

    fn params(theta1: f32, theta2: f32) -> Params {
        Params {
            mu: 120.0,
            amp: 70.0,
            theta1,
            theta2,
            blur: 1.1,
            offset: 9.0,
        }
    }

    /// The analytic Jacobian is the derivative of the residual.
    #[test]
    fn jacobian_matches_finite_differences() {
        let img: Vec<u8> = (0..31 * 31).map(|i| (100 + (i * 37) % 50) as u8).collect();
        let view = ImageView::from_u8_slice(31, 31, &img).unwrap();
        let disk = Disk::extract(view, 15.2, 14.9, INNER_RADIUS).unwrap();
        for (theta1, theta2) in [(0.2, 1.7), (0.5, 1.4), (2.0, 2.9)] {
            let p = params(theta1, theta2);
            let at_p = disk.normal_equations(&p);
            let ssr = |edit: Edit, h: f32| {
                let mut q = p;
                edit(&mut q, h);
                disk.normal_equations(&q).ssr
            };
            let edits: [(Edit, f32); PARAMS] = [
                (|p, h| p.mu += h, 0.5),
                (|p, h| p.amp += h, 0.5),
                (|p, h| p.theta1 += h, 0.01),
                (|p, h| p.theta2 += h, 0.01),
                (|p, h| p.blur += h, 0.01),
                (|p, h| p.offset += h, 0.5),
            ];
            for (k, (edit, h)) in edits.into_iter().enumerate() {
                // d(SSR)/dp = −2·Jᵀr
                let numeric = -(ssr(edit, h) - ssr(edit, -h)) / (4.0 * h);
                // Error relative to |∂I/∂p|·|r|, the largest value Jᵀr can have.
                let error = (numeric - at_p.jtr[k]).abs() / (at_p.jtj[k][k] * at_p.ssr).sqrt();
                assert!(
                    error < 0.02,
                    "θ = ({theta1}, {theta2}), parameter {k}: {numeric} vs {}",
                    at_p.jtr[k]
                );
            }
        }
    }

    #[test]
    fn edge_profile_approximates_erf_and_its_density() {
        // erf(x/√2) and φ(x) at x = 0, 0.5, 1, 2, 3.
        for (x, h, d) in [
            (0.0f32, 0.0f32, 0.398_942f32),
            (0.5, 0.382_925, 0.352_065),
            (1.0, 0.682_689, 0.241_971),
            (2.0, 0.954_500, 0.053_991),
            (3.0, 0.997_300, 0.004_432),
        ] {
            let (got_h, got_d) = edge(x * FRAC_1_SQRT_2);
            assert!((got_h - h).abs() < 6e-4, "h({x}) = {got_h}");
            assert!((got_d - d).abs() < 6e-3, "φ({x}) = {got_d}");
            assert_eq!(edge(-x * FRAC_1_SQRT_2).0, -got_h);
        }
    }

    #[test]
    fn std_errors_are_the_residual_scaled_least_squares_values() {
        let img: Vec<u8> = (0..31 * 31).map(|i| (100 + (i * 37) % 50) as u8).collect();
        let view = ImageView::from_u8_slice(31, 31, &img).unwrap();
        let disk = Disk::extract(view, 15.2, 14.9, INNER_RADIUS).unwrap();
        let Normal { jtj, ssr, .. } = disk.normal_equations(&params(0.2, 1.7));
        let variance = ssr / (jtj[0][0] - PARAMS as f32);
        let got = std_errors(&jtj, variance);
        for (k, got) in [(2, got[0]), (3, got[1])] {
            let mut unit = [0.0; PARAMS];
            unit[k] = 1.0;
            let column = solve_linear(&jtj, &unit).unwrap();
            // The column solves JᵀJ·c = e_k …
            for (i, row) in jtj.iter().enumerate() {
                let v: f32 = row.iter().zip(&column).map(|(a, b)| a * b).sum();
                assert!((v - unit[i]).abs() < 1e-2, "row {i}: {v}");
            }
            // … and its k-th entry times the variance is the squared error.
            assert!((got * got - variance * column[k]).abs() < 1e-3 * got * got);
        }
    }
}
