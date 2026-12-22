//! Chessboards with exactly known corners, rendered without sampling error.
//!
//! A [`Lattice`] places the corners; two image formations render it:
//!
//! - [`lattice_area_chessboard`] (and [`area_chessboard`]) — each pixel is
//!   the mean of the hard pattern over its unit square: an ideally sharp lens
//!   on a box-filtering sensor. Oblique sharp edges alias in this formation;
//!   blurring its output afterwards keeps that aliasing.
//! - [`optical_chessboard`] — the pattern is blurred by a Gaussian lens PSF
//!   and *then* integrated over each pixel, the order a camera forms an image
//!   in. Use it wherever a fixture stands for a real camera.

/// Chessboard lattice in image coordinates (px; pixel centres on integers,
/// y down).
///
/// Corners sit at `origin + cell·(k·e1 + m·e2)` for integers `k`, `m`, with
/// `e1 = (cos rotation, sin rotation)` and
/// `e2 = (cos(rotation + axis_angle), sin(rotation + axis_angle))` (radians).
/// `axis_angle = π/2` is a square board; other values shear it. Cell parity
/// matches [`aa_chessboard`](crate::aa_chessboard) for an unrotated square
/// board.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lattice {
    /// Cell side in px.
    pub cell: f32,
    /// Position of one corner.
    pub origin: (f32, f32),
    /// Angle of `e1` from the image x axis, radians.
    pub rotation: f32,
    /// Angle from `e1` to `e2`, radians, in `(0, π)`.
    pub axis_angle: f32,
}

impl Lattice {
    /// Square, unrotated board with `cell`-px cells and a corner at `origin`.
    pub fn new(cell: f32, origin: (f32, f32)) -> Self {
        Self {
            cell,
            origin,
            rotation: 0.0,
            axis_angle: core::f32::consts::FRAC_PI_2,
        }
    }

    /// The same board rotated by `rotation` radians.
    pub fn rotated(self, rotation: f32) -> Self {
        Self { rotation, ..self }
    }

    /// The same board with `axis_angle` radians between its axes.
    pub fn with_axis_angle(self, axis_angle: f32) -> Self {
        Self { axis_angle, ..self }
    }

    /// The corner nearest to `(x, y)`.
    pub fn nearest_corner(&self, x: f32, y: f32) -> (f32, f32) {
        let g = Geometry::new(self);
        let (x, y) = (f64::from(x), f64::from(y));
        let (k, m) = (g.u(0, x, y).round(), g.u(1, x, y).round());
        // The nearest corner is within cell/√2 of the point, which spans
        // (1/√2)/sin(axis_angle) lattice units along each axis; rounding adds
        // up to ½. That is one neighbour for axes 45°..135° apart.
        let sin = f64::from(self.axis_angle).sin();
        let reach = (0.5 + core::f64::consts::FRAC_1_SQRT_2 / sin).floor() as i32;
        let mut best = (f64::INFINITY, (0.0, 0.0));
        for dk in -reach..=reach {
            for dm in -reach..=reach {
                let (cx, cy) = g.corner(k + f64::from(dk), m + f64::from(dm));
                let d = (cx - x).hypot(cy - y);
                if d < best.0 {
                    best = (d, (cx, cy));
                }
            }
        }
        (best.1 .0 as f32, best.1 .1 as f32)
    }

    /// Every corner of a `size × size` image at least `margin` px inside its
    /// outermost pixel centres (`margin <= x, y <= size − 1 − margin`; a
    /// negative margin reaches outside the image), ordered along `e1` then
    /// `e2`.
    pub fn corners_within(&self, size: usize, margin: f32) -> Vec<(f32, f32)> {
        let g = Geometry::new(self);
        let (lo, hi) = (f64::from(margin), size as f64 - 1.0 - f64::from(margin));
        if lo > hi {
            return Vec::new();
        }
        let ((k0, k1), (m0, m1)) = (
            g.integer_range(0, lo, hi, lo, hi),
            g.integer_range(1, lo, hi, lo, hi),
        );
        let inside = |v: f64| (lo..=hi).contains(&v);
        let mut out = Vec::new();
        for k in k0..=k1 {
            for m in m0..=m1 {
                let (x, y) = g.corner(k as f64, m as f64);
                if inside(x) && inside(y) {
                    out.push((x as f32, y as f32));
                }
            }
        }
        out
    }
}

/// [`lattice_area_chessboard`] of an unrotated board whose axes are
/// `axis_angle` radians apart, with a corner at `offset`: axis-aligned for
/// `axis_angle = π/2`, otherwise with the vertical edge family sheared.
///
/// # Panics
///
/// If `axis_angle` is not in `(0, π)`.
pub fn area_chessboard(
    size: usize,
    cell: usize,
    offset: (f32, f32),
    axis_angle: f32,
    dark: u8,
    bright: u8,
) -> Vec<u8> {
    let lattice = Lattice::new(cell as f32, offset).with_axis_angle(axis_angle);
    lattice_area_chessboard(size, &lattice, dark, bright)
}

/// `size × size` chessboard whose pixels are the exact mean of the hard
/// pattern over their unit square (an ideally sharp lens on a box-filtering
/// sensor), rounded to `u8`; `dark` where the cell parity is even.
///
/// The edge positions carry no sub-sample quantization, so a refiner's error
/// against [`Lattice`] corners is its own error plus the 8-bit rounding.
///
/// # Panics
///
/// If `lattice.axis_angle` is not in `(0, π)`.
pub fn lattice_area_chessboard(size: usize, lattice: &Lattice, dark: u8, bright: u8) -> Vec<u8> {
    to_levels(&area_pattern(size, lattice), dark, bright)
}

/// `size × size` chessboard formed as a camera forms it: the hard pattern
/// blurred by an isotropic Gaussian lens PSF of standard deviation
/// `psf_sigma` px, then integrated over each pixel's unit square, rounded to
/// `u8`. `psf_sigma = 0` is [`lattice_area_chessboard`].
///
/// Evaluated as the Fourier series of the periodic pattern, each plane wave
/// scaled by the lens and pixel transfer functions. The dropped waves are far
/// below the 8-bit rounding. The number of waves grows as `(cell / σ)²`.
///
/// # Panics
///
/// If `lattice.axis_angle` is not in `(0, π)` or `psf_sigma` is negative or
/// not finite.
pub fn optical_chessboard(
    size: usize,
    lattice: &Lattice,
    psf_sigma: f32,
    dark: u8,
    bright: u8,
) -> Vec<u8> {
    to_levels(&optical_pattern(size, lattice, psf_sigma), dark, bright)
}

/// Pattern means in `[-1, 1]` (+1 on dark cells) to `u8` levels.
fn to_levels(pattern: &[f64], dark: u8, bright: u8) -> Vec<u8> {
    let mid = 0.5 * (f64::from(dark) + f64::from(bright));
    let half = 0.5 * (f64::from(bright) - f64::from(dark));
    pattern
        .iter()
        .map(|&v| (mid - half * v).round().clamp(0.0, 255.0) as u8)
        .collect()
}

/// Per-pixel mean of `s(u1)·s(u2)` over the unit square.
fn area_pattern(size: usize, lattice: &Lattice) -> Vec<f64> {
    let g = Geometry::new(lattice);
    let mut scratch = (Vec::new(), Vec::new());
    let mut out = Vec::with_capacity(size * size);
    for py in 0..size {
        for px in 0..size {
            out.push(g.pixel_mean(px as f64, py as f64, &mut scratch));
        }
    }
    out
}

/// Per-pixel mean of `s(u1)·s(u2)` blurred by the lens PSF.
fn optical_pattern(size: usize, lattice: &Lattice, psf_sigma: f32) -> Vec<f64> {
    assert!(
        psf_sigma.is_finite() && psf_sigma >= 0.0,
        "psf_sigma {psf_sigma} must be finite and non-negative"
    );
    if psf_sigma == 0.0 {
        return area_pattern(size, lattice);
    }
    let g = Geometry::new(lattice);
    let mut out = vec![0.0; size * size];
    let mut columns = vec![(0.0, 0.0); size];
    for wave in g.plane_waves(f64::from(psf_sigma)) {
        for (x, c) in columns.iter_mut().enumerate() {
            *c = (wave.k[0] * (x as f64 - g.origin[0])).sin_cos();
        }
        for (y, row) in out.chunks_exact_mut(size).enumerate() {
            let (sin_y, cos_y) = (wave.k[1] * (y as f64 - g.origin[1])).sin_cos();
            let (a, b) = (wave.amplitude * cos_y, wave.amplitude * sin_y);
            for (v, &(sin_x, cos_x)) in row.iter_mut().zip(&columns) {
                *v += a * cos_x - b * sin_x;
            }
        }
    }
    out
}

/// `amplitude · cos(k · (p − origin))`.
struct PlaneWave {
    k: [f64; 2],
    amplitude: f64,
}

/// Plane waves weaker than this (pattern units, `[-1, 1]`) are dropped.
const MIN_AMPLITUDE: f64 = 1e-9;

/// The lattice as `s(u1)·s(u2)`, `uᵢ = gradᵢ · (p − origin)`, with
/// [`square`] waves `s`.
struct Geometry {
    origin: [f64; 2],
    /// `∇uᵢ`: rows of `(cell·[e1 e2])⁻¹`.
    grad: [[f64; 2]; 2],
    /// `cell·e1`, `cell·e2`.
    step: [[f64; 2]; 2],
}

impl Geometry {
    fn new(l: &Lattice) -> Self {
        let alpha = f64::from(l.axis_angle);
        assert!(
            alpha > 0.0 && alpha < core::f64::consts::PI,
            "axis_angle {} outside (0, π)",
            l.axis_angle
        );
        let c = f64::from(l.cell);
        let r = f64::from(l.rotation);
        let e1 = [r.cos(), r.sin()];
        let e2 = [(r + alpha).cos(), (r + alpha).sin()];
        // det [e1 e2] = sin α.
        let det = c * alpha.sin();
        Self {
            origin: [f64::from(l.origin.0), f64::from(l.origin.1)],
            grad: [[e2[1] / det, -e2[0] / det], [-e1[1] / det, e1[0] / det]],
            step: [e1.map(|v| c * v), e2.map(|v| c * v)],
        }
    }

    #[inline]
    fn u(&self, i: usize, x: f64, y: f64) -> f64 {
        self.grad[i][0] * (x - self.origin[0]) + self.grad[i][1] * (y - self.origin[1])
    }

    #[inline]
    fn corner(&self, k: f64, m: f64) -> (f64, f64) {
        (
            self.origin[0] + k * self.step[0][0] + m * self.step[1][0],
            self.origin[1] + k * self.step[0][1] + m * self.step[1][1],
        )
    }

    #[inline]
    fn pattern(&self, x: f64, y: f64) -> f64 {
        square(self.u(0, x, y)) * square(self.u(1, x, y))
    }

    /// First and last integer value of `uᵢ` over a rectangle.
    fn integer_range(&self, i: usize, x0: f64, x1: f64, y0: f64, y1: f64) -> (i64, i64) {
        let v = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].map(|[x, y]| self.u(i, x, y));
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min).ceil();
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max).floor();
        (lo as i64, hi as i64)
    }

    /// Rows `y` in `(y0, y1)` where the integral across `[x0, x1]` stops
    /// being smooth: an edge crosses `x = x0` or `x = x1`, or a lattice
    /// corner lies inside the rectangle. Includes `y0` and `y1`; sorted.
    fn row_breaks(&self, x0: f64, x1: f64, y0: f64, y1: f64, ys: &mut Vec<f64>) {
        ys.clear();
        ys.extend([y0, y1]);
        for i in 0..2 {
            for xb in [x0, x1] {
                push_integer_crossings(ys, y0, y1, |y| self.u(i, xb, y));
            }
        }
        let ((k0, k1), (m0, m1)) = (
            self.integer_range(0, x0, x1, y0, y1),
            self.integer_range(1, x0, x1, y0, y1),
        );
        for k in k0..=k1 {
            for m in m0..=m1 {
                let (x, y) = self.corner(k as f64, m as f64);
                if x > x0 && x < x1 && y > y0 && y < y1 {
                    ys.push(y);
                }
            }
        }
        ys.sort_by(f64::total_cmp);
    }

    /// Edge crossings of row `y` in `(x0, x1)`, with `x0` and `x1`; sorted.
    fn column_breaks(&self, x0: f64, x1: f64, y: f64, xs: &mut Vec<f64>) {
        xs.clear();
        xs.extend([x0, x1]);
        for i in 0..2 {
            push_integer_crossings(xs, x0, x1, |x| self.u(i, x, y));
        }
        xs.sort_by(f64::total_cmp);
    }

    /// Mean of the pattern over the unit square centred on `(cx, cy)`.
    ///
    /// The integral across a row is exact (the pattern is piecewise constant
    /// between the row's edge crossings) and linear in `y` between the
    /// [`row_breaks`](Self::row_breaks), so the midpoint rule over `y` is
    /// exact too.
    fn pixel_mean(&self, cx: f64, cy: f64, scratch: &mut (Vec<f64>, Vec<f64>)) -> f64 {
        let (ys, xs) = scratch;
        let (x0, x1) = (cx - 0.5, cx + 0.5);
        self.row_breaks(x0, x1, cy - 0.5, cy + 0.5, ys);
        let mut sum = 0.0;
        for seg in ys.windows(2) {
            let ym = 0.5 * (seg[0] + seg[1]);
            self.column_breaks(x0, x1, ym, xs);
            let row: f64 = xs
                .windows(2)
                .map(|s| self.pattern(0.5 * (s[0] + s[1]), ym) * (s[1] - s[0]))
                .sum();
            sum += row * (seg[1] - seg[0]);
        }
        sum
    }

    /// Fourier series of the pattern after a Gaussian PSF of standard
    /// deviation `sigma` and the unit pixel aperture.
    ///
    /// `s(u) = 4/π Σ sin(πpu)/p` over odd `p`, and
    /// `sin a · sin b = ½[cos(a − b) − cos(a + b)]`, so each pair `(p, q)`
    /// gives two waves `k = π(p·∇u1 ∓ q·∇u2)`. The blur scales a wave by
    /// `exp(−σ²|k|²/2)` and the aperture by `sinc(kx/2)·sinc(ky/2)`.
    fn plane_waves(&self, sigma: f64) -> Vec<PlaneWave> {
        use core::f64::consts::PI;
        let sinc = |t: f64| if t == 0.0 { 1.0 } else { t.sin() / t };
        // `k · step1 = πp`, so waves the blur leaves above MIN_AMPLITUDE have
        // `p, q <= |k|·cell/π`.
        let k_max = (-2.0 * MIN_AMPLITUDE.ln()).sqrt() / sigma;
        let cell = self.step[0][0].hypot(self.step[0][1]);
        let last = (k_max * cell / PI).ceil() as usize;
        let mut waves = Vec::new();
        for p in (1..=last).step_by(2) {
            for q in (1..=last).step_by(2) {
                let (p, q) = (p as f64, q as f64);
                for sign in [1.0, -1.0] {
                    let k = [0, 1].map(|i| PI * (p * self.grad[0][i] - sign * q * self.grad[1][i]));
                    let amplitude = sign * 8.0 / (PI * PI * p * q)
                        * (-0.5 * sigma * sigma * (k[0] * k[0] + k[1] * k[1])).exp()
                        * sinc(0.5 * k[0])
                        * sinc(0.5 * k[1]);
                    if amplitude.abs() >= MIN_AMPLITUDE {
                        waves.push(PlaneWave { k, amplitude });
                    }
                }
            }
        }
        waves
    }
}

/// Square wave: `+1` where `floor(t)` is even, `−1` where it is odd.
#[inline]
fn square(t: f64) -> f64 {
    if t.floor().rem_euclid(2.0) == 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// Push every `t` in `(t0, t1)` where the affine `f(t)` takes an integer
/// value.
fn push_integer_crossings(out: &mut Vec<f64>, t0: f64, t1: f64, f: impl Fn(f64) -> f64) {
    let (f0, f1) = (f(t0), f(t1));
    if f0 == f1 {
        return;
    }
    let (lo, hi) = (f0.min(f1), f0.max(f1));
    let mut k = lo.ceil();
    while k <= hi {
        let t = t0 + (k - f0) / (f1 - f0) * (t1 - t0);
        if t > t0 && t < t1 {
            out.push(t);
        }
        k += 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEG: f32 = core::f32::consts::PI / 180.0;

    /// One axis of a unit pixel aperture blurred by a Gaussian PSF:
    /// `h(t) = Φ((t + ½)/σ) − Φ((t − ½)/σ)`, truncated at `|t| ≤ ½ + 5σ`.
    struct Aperture {
        sigma: f64,
        reach: f64,
    }

    impl Aperture {
        fn new(sigma: f64) -> Self {
            Self {
                sigma,
                reach: 0.5 + 5.0 * sigma,
            }
        }

        /// `h(t)`.
        fn density(&self, t: f64) -> f64 {
            normal_cdf((t + 0.5) / self.sigma) - normal_cdf((t - 0.5) / self.sigma)
        }

        /// `∫_{−∞}^{t} h`, from `∫ Φ(τ) dτ = τΦ(τ) + φ(τ)`.
        fn cumulative(&self, t: f64) -> f64 {
            let psi = |tau: f64| tau * normal_cdf(tau) + normal_pdf(tau);
            self.sigma * (psi((t + 0.5) / self.sigma) - psi((t - 0.5) / self.sigma))
        }
    }

    fn normal_pdf(t: f64) -> f64 {
        (-0.5 * t * t).exp() / (2.0 * core::f64::consts::PI).sqrt()
    }

    fn normal_cdf(t: f64) -> f64 {
        0.5 * (1.0 + erf(t / core::f64::consts::SQRT_2))
    }

    /// Error function, absolute error below 1.5·10⁻⁷ (Abramowitz & Stegun
    /// 7.1.26); exactly odd.
    fn erf(x: f64) -> f64 {
        let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
        let poly = t
            * (0.254_829_592
                + t * (-0.284_496_736
                    + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        let y = 1.0 - poly * (-x * x).exp();
        y.copysign(x)
    }

    /// Brute-force pixel mean over a `n × n` sub-sample grid, the reference
    /// for [`area_pattern`] (converges to the exact area as `n` grows).
    fn supersampled_area(size: usize, lattice: &Lattice, n: usize) -> Vec<f64> {
        let g = Geometry::new(lattice);
        let mut out = vec![0.0; size * size];
        for py in 0..size {
            for px in 0..size {
                let mut acc = 0.0;
                for sy in 0..n {
                    let y = py as f64 + (sy as f64 + 0.5) / n as f64 - 0.5;
                    for sx in 0..n {
                        let x = px as f64 + (sx as f64 + 0.5) / n as f64 - 0.5;
                        acc += g.pattern(x, y);
                    }
                }
                out[py * size + px] = acc / (n * n) as f64;
            }
        }
        out
    }

    /// Axis-aligned, sheared and rotated boards agree with a
    /// 256×256-sub-sample brute force to within the final 8-bit rounding
    /// (0.5) plus the brute force's own edge error (under 1/512 px of a
    /// 160-level step, 0.31). An edge misplaced by 0.01 px would show as a
    /// 1.6-level error.
    #[test]
    fn area_board_matches_brute_force() {
        const SIZE: usize = 14;
        for lattice in [
            Lattice::new(5.0, (6.3, 7.55)),
            Lattice::new(5.0, (6.71, 6.2)).with_axis_angle(60.0 * DEG),
            Lattice::new(5.0, (7.05, 6.9)).with_axis_angle(115.0 * DEG),
            Lattice::new(5.0, (6.37, 6.81)).rotated(8.0 * DEG),
            Lattice::new(5.0, (7.12, 6.44)).rotated(45.0 * DEG),
            Lattice::new(5.0, (6.58, 7.23))
                .rotated(-23.0 * DEG)
                .with_axis_angle(70.0 * DEG),
        ] {
            let got = lattice_area_chessboard(SIZE, &lattice, 40, 200);
            let want = supersampled_area(SIZE, &lattice, 256);
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let w = 120.0 - 80.0 * w;
                assert!(
                    (f64::from(g) - w).abs() <= 0.5 + 0.32,
                    "{lattice:?}: pixel {i} = {g}, brute force {w}"
                );
            }
        }
    }

    /// A chessboard is point-symmetric about each corner, so with the corner
    /// on a pixel centre the rendered image is symmetric about it, in both
    /// formations: the true corner is where the lattice says it is.
    #[test]
    fn boards_are_point_symmetric_about_corner() {
        const SIZE: usize = 21;
        for lattice in [
            Lattice::new(6.0, (10.0, 10.0)).with_axis_angle(60.0 * DEG),
            Lattice::new(6.0, (10.0, 10.0)).rotated(8.0 * DEG),
        ] {
            let area = area_pattern(SIZE, &lattice);
            let optical = optical_pattern(SIZE, &lattice, 0.7);
            for img in [&area, &optical] {
                for k in 0..SIZE * SIZE {
                    let mirror = SIZE * SIZE - 1 - k;
                    assert!((img[k] - img[mirror]).abs() < 1e-9, "{lattice:?} pixel {k}");
                }
            }
            // Not trivially symmetric: the board has both levels.
            assert!(area.contains(&1.0) && area.contains(&-1.0));
        }
    }

    /// On an unrotated square board the pattern and the blurred aperture are
    /// both separable, so each pixel is the product of two 1-D integrals
    /// `∫ h(t − n)·s((t − o)/c) dt`, each a sum over the edges. The Fourier
    /// series reproduces them.
    #[test]
    fn optical_board_matches_separable_form() {
        const SIZE: usize = 16;
        let (cell, origin, sigma) = (5.0f64, (7.3f64, 8.62f64), 0.8f64);
        let ap = Aperture::new(sigma);
        let one_d = |n: f64, o: f64| {
            // Edges at o + k·c; s = +1 on [o, o + c).
            let (lo, hi) = (n - ap.reach, n + ap.reach);
            let mut xs = vec![lo, hi];
            push_integer_crossings(&mut xs, lo, hi, |t| (t - o) / cell);
            xs.sort_by(f64::total_cmp);
            xs.windows(2)
                .map(|s| {
                    let m = 0.5 * (s[0] + s[1]);
                    square((m - o) / cell) * (ap.cumulative(s[1] - n) - ap.cumulative(s[0] - n))
                })
                .sum::<f64>()
        };
        let lattice = Lattice::new(cell as f32, (origin.0 as f32, origin.1 as f32));
        let got = optical_pattern(SIZE, &lattice, sigma as f32);
        let o = (f64::from(lattice.origin.0), f64::from(lattice.origin.1));
        for py in 0..SIZE {
            for px in 0..SIZE {
                let want = one_d(px as f64, o.0) * one_d(py as f64, o.1);
                let g = got[py * SIZE + px];
                assert!((g - want).abs() < 1e-6, "pixel ({px}, {py}): {g} vs {want}");
            }
        }
    }

    /// Rotated and sheared boards against a brute force: the blurred
    /// aperture `h(x)·h(y)` integrated against the pattern on a fine
    /// midpoint grid of 1/128 px (an edge cut by the grid moves its weight by
    /// at most half a step, so the brute force is good to a few 10⁻³).
    #[test]
    fn optical_board_matches_brute_force() {
        let sigma = 0.6f64;
        let ap = Aperture::new(sigma);
        let n = 128usize;
        for lattice in [
            Lattice::new(5.0, (3.31, 3.77)).rotated(8.0 * DEG),
            Lattice::new(5.0, (3.62, 3.18))
                .rotated(30.0 * DEG)
                .with_axis_angle(65.0 * DEG),
        ] {
            let g = Geometry::new(&lattice);
            let got = optical_pattern(7, &lattice, sigma as f32);
            for (px, py) in [(3usize, 3usize), (4, 2), (2, 5)] {
                let (cx, cy) = (px as f64, py as f64);
                let steps = (2.0 * ap.reach * n as f64).ceil() as usize;
                let dt = 2.0 * ap.reach / steps as f64;
                let w: Vec<f64> = (0..steps)
                    .map(|i| ap.density(-ap.reach + (i as f64 + 0.5) * dt) * dt)
                    .collect();
                let mut want = 0.0;
                for (j, wy) in w.iter().enumerate() {
                    let y = cy - ap.reach + (j as f64 + 0.5) * dt;
                    for (i, wx) in w.iter().enumerate() {
                        let x = cx - ap.reach + (i as f64 + 0.5) * dt;
                        want += wx * wy * g.pattern(x, y);
                    }
                }
                let got = got[py * 7 + px];
                assert!(
                    (got - want).abs() < 4e-3,
                    "{lattice:?} pixel ({px}, {py}): {got} vs brute force {want}"
                );
            }
        }
    }

    #[test]
    fn nearest_corner_finds_the_lattice_corner() {
        let l = Lattice::new(8.0, (20.3, 19.6))
            .rotated(12.0 * DEG)
            .with_axis_angle(75.0 * DEG);
        let g = Geometry::new(&l);
        for (k, m) in [(0.0, 0.0), (2.0, -1.0), (-3.0, 4.0)] {
            let (x, y) = g.corner(k, m);
            let (nx, ny) = l.nearest_corner(x as f32 + 0.9, y as f32 - 1.1);
            assert!((f64::from(nx) - x).abs() < 1e-4 && (f64::from(ny) - y).abs() < 1e-4);
        }
    }
    /// On strongly sheared boards the lattice coordinates rounded one by one
    /// miss the nearest corner; the search agrees with a brute force over
    /// every corner around the point.
    #[test]
    fn nearest_corner_is_the_euclidean_nearest_on_sheared_boards() {
        for axis in [60.0, 115.0, 30.0, 15.0] {
            let l = Lattice::new(7.0, (30.2, 29.7))
                .rotated(9.0 * DEG)
                .with_axis_angle(axis * DEG);
            let all = l.corners_within(61, 0.0);
            for i in 0..400 {
                let (x, y) = (25.0 + (i % 20) as f32 * 0.53, 25.0 + (i / 20) as f32 * 0.53);
                let distance = |c: (f32, f32)| (c.0 - x).hypot(c.1 - y);
                let want = all
                    .iter()
                    .map(|&c| distance(c))
                    .fold(f32::INFINITY, f32::min);
                let got = distance(l.nearest_corner(x, y));
                assert!(
                    (got - want).abs() < 1e-4,
                    "{axis}° ({x}, {y}): {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn corners_within_lists_every_corner_once() {
        // Corners at 3.5 + 8k: 11.5, 19.5, 27.5 lie in [10, 29].
        let square = Lattice::new(8.0, (3.5, 3.5)).corners_within(40, 10.0);
        let want: Vec<_> = [11.5, 19.5, 27.5]
            .iter()
            .flat_map(|&x| [11.5, 19.5, 27.5].map(|y| (x, y)))
            .collect();
        assert_eq!(square.len(), want.len());
        for (got, want) in square.iter().zip(&want) {
            assert!(
                (got.0 - want.0).hypot(got.1 - want.1) < 1e-4,
                "{got:?} vs {want:?}"
            );
        }

        // Density check on an oblique board: area / cell area, to within the
        // perimeter band.
        let l = Lattice::new(6.0, (1.0, 2.0))
            .rotated(33.0 * DEG)
            .with_axis_angle(70.0 * DEG);
        let n = l.corners_within(301, 0.0).len() as f64;
        let expected = 300.0 * 300.0 / (36.0 * (70.0 * f64::from(DEG)).sin());
        assert!((n / expected - 1.0).abs() < 0.02, "{n} vs {expected}");
        assert!(l.corners_within(20, 15.0).is_empty());
    }
}
