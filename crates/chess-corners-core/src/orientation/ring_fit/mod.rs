//! Ring-fit two-axis orientation method.
//!
//! Fits the parametric two-axis intensity model
//! `I(φ) = μ + A·tanh(β·sin(φ−θ₁))·tanh(β·sin(φ−θ₂))` to 16 ring
//! samples via Gauss-Newton seeded from the 2nd-harmonic orientation,
//! with deterministic grid-search fallback for extreme-skew traces. Each
//! axis carries the residual-scaled least-squares standard error of the
//! fit ([`std_errors`]).
//!
//! Submodules:
//!
//! - [`solver`] — Gauss-Newton body, linear algebra, canonicalization.
//! - [`seed`] — 2nd-harmonic seeding plus the cached models of the
//!   deterministic seed grid.
//! - [`robust`] — top-level `fit_ring` entry: suspicion gating and the
//!   grid-search fallback that fires when the primary Gauss-Newton solve
//!   looks wrong.

mod robust;
mod seed;
mod solver;
#[cfg(test)]
mod tests;

/// Smoothing slope of the tanh sign approximation used in the
/// intensity model. Fixed constant — not a fit parameter. Reflects
/// the effective ring-integration blur at the sampled radius.
pub(super) const TANH_BETA: f32 = 4.0;

/// Floor on `|amp|` used when forming the relative residual and the
/// suspicion gate. Below this the fit is essentially degenerate.
pub(super) const AMP_FLOOR: f32 = 1.0;

/// Sine and cosine of `φ` and of `2φ`, where `φ = atan2(dy, dx)` is the angle
/// of a sample of the ring.
///
/// A table, because the result must not depend on who computes them: a compiler
/// that folds constants, and the `atan2` and `sin` of each platform, round
/// some of these values differently.
pub(super) struct RingTrig {
    pub sin: [f32; 16],
    pub cos: [f32; 16],
    pub sin2: [f32; 16],
    pub cos2: [f32; 16],
}

/// In the order of [`RING`](crate::detect::chess::ring::RING).
#[rustfmt::skip]
pub(super) const RING_TRIG: RingTrig = RingTrig {
    sin: [
        -1.0, -0.9284767, -0.70710677, -0.37139067, 0.0, 0.37139067, 0.70710677, 0.9284767,
        1.0, 0.9284767, 0.70710677, 0.37139073, 1.509958e-7, -0.37139073, -0.70710677, -0.9284767,
    ],
    cos: [
        -4.371139e-8, 0.37139064, 0.70710677, 0.9284767, 1.0, 0.9284767, 0.70710677, 0.37139064,
        -4.371139e-8, -0.3713906, -0.70710677, -0.9284767, -1.0, -0.9284767, -0.70710677, -0.3713906,
    ],
    sin2: [
        8.742278e-8, -0.6896551, -1.0, -0.6896552, 0.0, 0.6896552, 1.0, 0.6896551,
        -8.742278e-8, -0.68965507, -1.0, -0.68965524, -3.019916e-7, 0.68965524, 1.0, 0.68965507,
    ],
    cos2: [
        -1.0, -0.72413796, -4.371139e-8, 0.72413796, 1.0, 0.72413796, -4.371139e-8, -0.72413796,
        -1.0, -0.724138, 1.1924881e-8, 0.72413784, 1.0, 0.72413784, 1.1924881e-8, -0.724138,
    ],
};

/// Axes fitted at one corner, with the conventions of
/// [`CornerDescriptor`](crate::CornerDescriptor).
#[derive(Clone, Copy, Debug)]
pub struct TwoAxisFit {
    /// Bright/dark amplitude `|A|` (≥ 0), in gray levels.
    pub amp: f32,
    /// First axis, radians in `[0, π)`.
    pub theta1: f32,
    /// Second axis, radians in `(theta1, theta1 + π)`.
    pub theta2: f32,
    /// Residual-scaled least-squares standard error of `theta1` (radians).
    pub fit_std_error_theta1: f32,
    /// Residual-scaled least-squares standard error of `theta2` (radians).
    pub fit_std_error_theta2: f32,
    /// RMS residual of the intensity model, in gray levels.
    pub rms: f32,
}

pub(crate) use robust::fit_ring;
pub(crate) use solver::{canonicalize, degenerate_fit, solve_linear, std_errors};
