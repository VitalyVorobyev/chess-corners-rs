//! Two-axis projective orientation fit at a chessboard corner.
//!
//! The detector lifts each subpixel corner to an [`AxisFitResult`] that
//! carries the two local grid-axis directions, the standard error of
//! each axis fit, and a residual RMS. The actual fit is pluggable via
//! [`OrientationMethod`].
//!
//! [`fit_axes_at_point`] is the public entry point: it samples the
//! ring at `(cx, cy)` and dispatches to the chosen method. A
//! crate-private `fit_axes_from_samples` variant accepts pre-sampled
//! ring values directly and backs this module's own unit tests.
//!
//! New algorithm variants plug into the [`OrientationMethod`] enum without
//! breaking SemVer thanks to the `#[non_exhaustive]` attribute.

mod api;
mod descriptor;
mod disk_fit;
mod ring_fit;

use crate::detect::chess::ring::ring_offsets;
use crate::imageview::ImageView;
use descriptor::{ring_angles, sample_ring};

pub use api::{fit_axes_at_point, AxisFitResult};
pub use descriptor::describe_corners;

/// Method used to fit the two grid axes at a detected corner.
///
/// [`Self::RingFit`] is the default. [`Self::DiskFit`] reads every pixel
/// around the corner instead of 16 samples; it is more accurate and costs
/// more time.
///
/// All variants emit `axes[0]` and `axes[1]` under the same canonical
/// convention documented on [`crate::CornerDescriptor`]:
/// `axes[0].angle ∈ [0, π)`, `axes[1].angle ∈ (axes[0].angle,
/// axes[0].angle + π)`, and the CCW arc `(axes[0], axes[1])` is a *dark*
/// sector of the corner. Downstream consumers can therefore compare
/// `axes[0]` slot parity between corners regardless of which method
/// produced them.
//
// `f32` payloads disqualify the enum from `Eq` derive; we keep
// `PartialEq` only and rely on the manual variants for matching.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum OrientationMethod {
    /// Fit the parametric two-axis chessboard intensity model
    /// `I(φ) = μ + A·tanh(β·sin(φ−θ₁))·tanh(β·sin(φ−θ₂))` to 16
    /// ring samples via Gauss-Newton seeded from the 2nd-harmonic
    /// orientation. Suspicious local minima are retried from a small
    /// deterministic seed grid over the same 16 samples. When a
    /// radius-10 detector ring is used and the fit still looks
    /// suspicious, the canonical radius-5 ring is sampled as a cheap
    /// safety check and used when it produces a valid contrast/residual
    /// fit. Each axis reports the residual-scaled least-squares standard
    /// error of this fit ([`crate::AxisEstimate::fit_std_error`]).
    ///
    /// This is the **default** method: fast, and accurate enough to find a
    /// board. Overexposed squares turn its axes by about 3°.
    #[default]
    RingFit,
    /// Fit a model of the blurred corner to every pixel within 5.5 px, and
    /// within 8 px where the disk stays clear of the neighbouring corners.
    ///
    /// The model covers what moves the edges of a real corner: clipped
    /// (overexposed) pixels, squares that print or expose larger or smaller
    /// than drawn, unknown blur, and axes far from 90° apart. On such images
    /// [`Self::RingFit`] is off by a few degrees. Use this method when the
    /// axis angles matter; it costs several times more per corner.
    /// On squares below about 15 px with strong blur the disk reaches the
    /// neighbouring corners, and [`Self::RingFit`] leaves fewer axes far off.
    ///
    /// Output axes use the same canonical convention as [`Self::RingFit`]
    /// — see the type-level doc comment above and
    /// [`crate::CornerDescriptor`]. Each axis reports the residual-scaled
    /// least-squares standard error over the disk pixels, which is 3 to 5
    /// times smaller than that of [`Self::RingFit`]
    /// ([`crate::AxisEstimate::fit_std_error`] gives gates for both).
    DiskFit,
}

use ring_fit::TwoAxisFit;

/// Image-side RingFit entry point. Radius-10 detector rings sample
/// farther from the candidate center. On very small extreme-skew corners
/// that outer trace can cross the wrong sectors. If the outer fit already
/// looks suspicious, retry the canonical radius-5 trace and use it as a
/// cheap safety fallback.
pub(crate) fn ring_fit_for_image(
    view: ImageView<'_>,
    cx: f32,
    cy: f32,
    radius: u32,
    samples: &[f32; 16],
    ring_phi: &[f32; 16],
) -> TwoAxisFit {
    let outer = ring_fit::fit_ring(samples, ring_phi);
    if radius != 10 || !ring_fit::fit_is_suspicious(&outer) {
        return outer;
    }

    let inner_ring = ring_offsets(5);
    let inner_phi = ring_angles(inner_ring);
    let inner_samples = sample_ring(view.data, view.width, view.height, cx, cy, inner_ring);
    let inner = ring_fit::fit_ring(&inner_samples, &inner_phi);

    if inner.amp >= 1.0 && inner.rms.is_finite() {
        inner
    } else {
        outer
    }
}

/// Test reference for the axis standard error, in f64: for the model
/// `y = μ + A·q(θ₁, θ₂)`, `model[i] = [q, ∂q/∂θ₁, ∂q/∂θ₂]` at the reported
/// axes. Solves `μ` and `A` by linear least squares at those axes and
/// returns `sqrt([(JᵀJ)⁻¹]θθ · SSR / (N − 4))` for both axes.
#[cfg(test)]
pub(crate) fn reference_std_errors(model: &[[f64; 3]], y: &[f64]) -> [f64; 2] {
    let n = y.len() as f64;
    let (sq, sy) = (
        model.iter().map(|m| m[0]).sum::<f64>(),
        y.iter().sum::<f64>(),
    );
    let sqq: f64 = model.iter().map(|m| m[0] * m[0]).sum();
    let sqy: f64 = model.iter().zip(y).map(|(m, v)| m[0] * v).sum();
    let amp = (sqy - sq * sy / n) / (sqq - sq * sq / n);
    let mu = (sy - amp * sq) / n;
    let mut jtj = [[0.0f64; 4]; 4];
    let mut ssr = 0.0;
    for (m, v) in model.iter().zip(y) {
        let j = [1.0, m[0], amp * m[1], amp * m[2]];
        for k in 0..4 {
            for l in 0..4 {
                jtj[k][l] += j[k] * j[l];
            }
        }
        ssr += (v - mu - amp * m[0]).powi(2);
    }
    // Gauss-Jordan inverse of the 4×4 normal matrix.
    let mut a = [[0.0f64; 8]; 4];
    for i in 0..4 {
        a[i][..4].copy_from_slice(&jtj[i]);
        a[i][4 + i] = 1.0;
    }
    for i in 0..4 {
        let p = (i..4)
            .max_by(|&r, &s| a[r][i].abs().total_cmp(&a[s][i].abs()))
            .expect("non-empty range");
        a.swap(i, p);
        let piv = a[i][i];
        for v in a[i].iter_mut() {
            *v /= piv;
        }
        let row = a[i];
        for (k, r) in a.iter_mut().enumerate() {
            if k != i {
                let f = r[i];
                for (x, y) in r.iter_mut().zip(row.iter()) {
                    *x -= f * y;
                }
            }
        }
    }
    let s2 = ssr / (n - 4.0);
    [(a[2][6] * s2).sqrt(), (a[3][7] * s2).sqrt()]
}
