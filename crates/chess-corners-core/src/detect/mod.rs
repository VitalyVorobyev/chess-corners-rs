//! Feature-detection pipelines.
//!
//! Two independent detector families share a common output type:
//!
//! - [`chess`] — the ChESS (Chess-board Extraction by Subtraction and
//!   Summation) detector: 16-sample ring kernel, NMS, cluster filtering,
//!   pluggable subpixel refinement.
//! - [`radon`] — the Duda-Frese (2018) localized Radon detector:
//!   integral-image (SAT) ray sums, peak detection, Gaussian peak fit.
//!
//! Both families produce the same [`Corner`] / [`CornerDescriptor`]
//! values, then go through the orthogonal subpixel-refinement and
//! orientation-fit stages defined in [`crate::refine`] and
//! [`crate::orientation`].

pub mod chess;
pub mod dense;
mod merge;
mod neighbors;
pub mod radon;

pub use chess::detect::{
    detect_corners_from_response, detect_corners_from_response_with_refiner,
    detect_peaks_from_response_with_refine_radius, find_corners_u8, refine_corners_on_image,
    refine_corners_on_image_with_fallback,
};
pub use merge::merge_corners_simple;
pub(crate) use neighbors::{count_positive_neighbors, is_local_max};

/// A detected corner candidate (subpixel position with raw response strength).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Corner {
    /// Subpixel x coordinate in image pixels.
    pub x: f32,
    /// Subpixel y coordinate in image pixels.
    pub y: f32,
    /// Raw detector response at the integer peak (before refinement).
    pub strength: f32,
    /// See [`Corner::at_fallback_position`].
    pub(crate) at_fallback: bool,
}

impl Corner {
    /// Construct a [`Corner`].
    #[inline]
    pub fn new(x: f32, y: f32, strength: f32) -> Self {
        Self {
            x,
            y,
            strength,
            at_fallback: false,
        }
    }

    /// Whether a refiner ran on this corner but did not place it: it rejected
    /// the corner or did not converge. The corner then sits at the position
    /// of the fallback refiner, at its Radon peak fit, or at the saddle-point
    /// fit around the detected pixel, which are less accurate.
    #[doc(hidden)]
    #[inline]
    pub fn at_fallback_position(&self) -> bool {
        self.at_fallback
    }
}

/// How many candidates a peak search dropped, by reason. A candidate is a
/// local maximum of the response above the acceptance threshold.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct PeakRejects {
    /// The strongest value of the searched response, at least 0.
    pub strongest_response: f32,
    /// Fewer than `min_cluster_size` neighbours have a positive response.
    pub isolated: usize,
    /// The image around a Radon peak is not a saddle. Always 0 for ChESS.
    pub not_saddle: usize,
}

impl PeakRejects {
    /// Nothing dropped yet from the search of `response`.
    pub(crate) fn of_response(response: &[f32]) -> Self {
        Self {
            strongest_response: response.iter().copied().fold(0.0, f32::max),
            ..Self::default()
        }
    }
}

/// Where a peak search reports the candidates it drops. A search without a
/// report uses `()`, which compiles to nothing.
pub(crate) trait RejectSink: Default + Send {
    fn isolated(&mut self) {}
    fn not_saddle(&mut self) {}
    /// Add what another row of the same search dropped.
    #[cfg(feature = "rayon")]
    fn absorb(&mut self, _other: Self) {}
}

impl RejectSink for () {}

impl RejectSink for PeakRejects {
    fn isolated(&mut self) {
        self.isolated += 1;
    }
    fn not_saddle(&mut self) {
        self.not_saddle += 1;
    }
    #[cfg(feature = "rayon")]
    fn absorb(&mut self, other: Self) {
        self.isolated += other.isolated;
        self.not_saddle += other.not_saddle;
    }
}

/// Direction of one local grid axis with the standard error of its fit.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct AxisEstimate {
    /// Axis direction, radians in `[0, 2π)`.
    ///
    /// See [`CornerDescriptor`] for the joint polarity convention.
    pub angle: f32,
    /// Residual-based least-squares standard error of the fit for
    /// [`angle`](Self::angle), in radians:
    /// `sqrt([(JᵀJ)⁻¹]θθ · SSR / (N − P))` for the intensity model with
    /// `P` parameters fitted by the orientation method to `N` values
    /// (`RingFit`: 16 ring samples, `P = 4`; `DiskFit`: the pixels of its
    /// disk, `P = 6`).
    ///
    /// A fit-quality score for ranking and gating axes, not a calibrated
    /// error bound: it does not contain the bias of the fit, which can be
    /// larger (`RingFit`: up to about 2° on clean corners and several
    /// degrees on overexposed ones). Larger means a less reliable axis; `π`
    /// means no information. The scale depends on the method: `DiskFit`
    /// reports values 3 to 5 times smaller than `RingFit`. A gate can start
    /// at about 3° for `DiskFit` and 15° for `RingFit`. It is computed
    /// whenever orientation is enabled.
    pub fit_std_error: f32,
}

impl AxisEstimate {
    /// Construct an [`AxisEstimate`] from an axis direction and the
    /// standard error of its fit, both in radians.
    #[inline]
    pub fn new(angle: f32, fit_std_error: f32) -> Self {
        Self {
            angle,
            fit_std_error,
        }
    }
}

/// Describes a detected chessboard corner in full-resolution image coordinates.
///
/// # Axis polarity convention
///
/// Local chessboard corner intensity patterns have exact 180° symmetry,
/// so assigning an absolute `[0, 2π)` direction to any single axis ray
/// is not possible from ring-local data. Instead the two axes are
/// reported jointly:
///
/// - `axes[0].angle` lies in `[0, π)` — the "line direction" of axis 1.
/// - `axes[1].angle` lies in `(axes[0].angle, axes[0].angle + π) ⊂ [0, 2π)`.
///
/// Together they satisfy: rotating CCW (in the usual `atan2(dy, dx)`
/// sense — note: in image pixel coordinates with y-axis pointing down,
/// this is a clockwise visual rotation) from `axes[0].angle` toward
/// `axes[1].angle` traverses a **dark** sector of the corner. The
/// second half-turn (`axes[0].angle + π → axes[1].angle + π`) crosses
/// the second dark sector; the two remaining sectors are bright.
///
/// Each axis direction is signed as a `f32` in `[0, 2π)`; the axes are
/// **not** assumed orthogonal (holds up under projective warp).
///
/// All [`crate::OrientationMethod`] variants emit axes
/// under this same convention, so consumers may compare `axes[0]`
/// (e.g. for slot-parity matching between cardinal grid neighbours)
/// across methods without method-aware translation.
///
/// # Orientation skipped
///
/// [`axes`](Self::axes) is `None` when the per-corner orientation fit was
/// skipped — the dominant per-corner cost. Consumers that derive board
/// geometry themselves can disable it (the orientation method is `None` in
/// the detector configuration); position and response are still produced.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct CornerDescriptor {
    /// Subpixel position in full-resolution image pixels.
    pub x: f32,
    /// Subpixel y position in full-resolution image pixels.
    pub y: f32,

    /// Raw, **unnormalized** detector response at the detected peak. For
    /// the ChESS path this is `R = SR − DR − 16·MR`
    /// (see [`chess_response_u8`](crate::chess_response_u8)). Units are 8-bit
    /// pixel sums; data-dependent. Do not interpret it as a probability,
    /// a contrast, or a normalized strength.
    pub response: f32,

    /// The two local grid axis directions with the standard error of each
    /// axis fit ([`AxisEstimate::fit_std_error`], not a calibrated error
    /// bound), or
    /// `None` when the orientation fit was skipped (orientation disabled in
    /// the detector configuration).
    pub axes: Option<[AxisEstimate; 2]>,
}

impl CornerDescriptor {
    /// Construct a [`CornerDescriptor`] with a fitted orientation.
    #[inline]
    pub fn new(x: f32, y: f32, response: f32, axes: [AxisEstimate; 2]) -> Self {
        Self {
            x,
            y,
            response,
            axes: Some(axes),
        }
    }

    /// Construct a [`CornerDescriptor`] with the orientation fit skipped, so
    /// [`axes`](Self::axes) is `None`.
    #[inline]
    pub fn without_axes(x: f32, y: f32, response: f32) -> Self {
        Self {
            x,
            y,
            response,
            axes: None,
        }
    }
}
