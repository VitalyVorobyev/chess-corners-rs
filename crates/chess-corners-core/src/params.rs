//! Low-level ChESS detection parameters.
//!
//! [`ChessParams`] is the parameter bundle consumed by the ChESS
//! response and detection stages. It is re-exported from the crate
//! root as part of the low-level contract: the `chess-corners` facade
//! lowers its `DetectorConfig` onto it, and callers driving the
//! response and detection stages directly construct it themselves.

// The settings that become constants keep working until 3.0.
#![allow(deprecated)]

use crate::detect::chess::ring::RingOffsets;
use crate::orientation::OrientationMethod;
use crate::refine::CenterOfMassConfig;
use serde::{Deserialize, Serialize};

/// Tunable parameters for the ChESS response computation and corner detection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct ChessParams {
    /// Use the larger r=10 ring instead of the canonical r=5.
    #[deprecated(
        since = "2.4.0",
        note = "3.0 keeps the ring of radius 5 only; for blurred boards lower the threshold instead"
    )]
    pub use_radius10: bool,
    /// Absolute response floor: a corner is kept when its raw ChESS
    /// response exceeds this value (strict `>`). `0.0` accepts every
    /// strictly-positive response — the paper's contract.
    pub threshold: f32,
    /// Non-maximum suppression radius (in pixels).
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes it at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    pub nms_radius: u32,
    /// Minimum count of positive-response neighbors in NMS window
    /// to accept a corner (rejects isolated noise).
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes it at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    pub min_cluster_size: u32,
    /// ChESS's subpixel localizer: the response-weighted center of mass
    /// of the response map around each peak. An image refiner, run as a
    /// separate stage ([`refine_corners_on_image`](crate::refine_corners_on_image)),
    /// replaces it.
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes its radius at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    pub center_of_mass: CenterOfMassConfig,
    /// Orientation-fit method used to estimate the two grid axes at
    /// each detected corner, or `None` to skip the fit entirely (every
    /// descriptor then carries `axes: None`). Default
    /// `Some(`[`OrientationMethod::RingFit`]`)` fits the parametric
    /// two-axis model with robust seeding and calibrated per-axis
    /// uncertainties.
    #[serde(default = "default_orientation_method")]
    pub orientation_method: Option<OrientationMethod>,
}

#[inline]
fn default_orientation_method() -> Option<OrientationMethod> {
    Some(OrientationMethod::default())
}

impl Default for ChessParams {
    fn default() -> Self {
        Self {
            use_radius10: false,
            // Paper's contract: accept every strictly-positive ChESS
            // response. `threshold = 0.0` combined with the strict
            // comparison in `detect_corners_from_response` gives
            // "R > 0 ⇒ corner". The facade raises this to a denoise
            // floor for real images.
            threshold: 0.0,
            nms_radius: Self::DEFAULT_NMS_RADIUS,
            min_cluster_size: Self::DEFAULT_MIN_CLUSTER_SIZE,
            center_of_mass: CenterOfMassConfig::default(),
            orientation_method: Some(OrientationMethod::default()),
        }
    }
}

impl ChessParams {
    /// Default non-maximum-suppression half-radius, in pixels. Single
    /// source of truth shared with the `chess-corners` facade's
    /// `DetectionParams` default.
    pub const DEFAULT_NMS_RADIUS: u32 = 2;
    /// Default minimum count of positive-response neighbours required to
    /// accept a cluster. Single source of truth shared with the
    /// `chess-corners` facade's `DetectionParams` default.
    pub const DEFAULT_MIN_CLUSTER_SIZE: u32 = 2;

    /// Ring radius in pixels selected by [`Self::use_radius10`]: `10`
    /// when set, `5` otherwise.
    #[inline]
    pub fn ring_radius(&self) -> u32 {
        if self.use_radius10 {
            10
        } else {
            5
        }
    }

    #[inline]
    pub(crate) fn ring(&self) -> RingOffsets {
        RingOffsets::from_radius(self.ring_radius())
    }
}
