// The settings that become constants keep working until 3.0.
#![allow(deprecated)]

use chess_corners_core::CenterOfMassConfig;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Detector kernel / ring selection
// ---------------------------------------------------------------------------

/// ChESS sampling ring radius. Selects the `r=5` (canonical) or `r=10`
/// (broad) ring used by the dense response kernel.
#[deprecated(
    since = "2.4.0",
    note = "3.0 keeps the ring of radius 5 only; for blurred boards lower the threshold instead"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ChessRing {
    /// Paper-default radius-5 ring (16 samples).
    #[default]
    Canonical,
    /// Radius-10 ring. Larger support window for callers that want the
    /// detector to sample farther from the candidate center.
    Broad,
}

// ---------------------------------------------------------------------------
// Per-strategy config
// ---------------------------------------------------------------------------

/// Configuration for the ChESS detector branch of [`crate::DetectionStrategy`].
///
/// Its setting is [`on_refiner_reject`](ChessConfig::on_refiner_reject), which
/// can give the corners an image refiner rejects or does not converge on their
/// center-of-mass position. The other two become constants in 3.0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct ChessConfig {
    /// Detector ring radius. `Canonical` selects the paper's `r=5`,
    /// `Broad` selects `r=10`. Descriptors sample at this same radius.
    #[deprecated(
        since = "2.4.0",
        note = "3.0 keeps the ring of radius 5 only; for blurred boards lower the threshold instead"
    )]
    pub ring: ChessRing,
    /// ChESS's subpixel localizer: the response-weighted center of mass of
    /// the response map around each integer peak. It gives every corner its
    /// final position unless an image refiner
    /// ([`DetectorConfig::refiner`](crate::DetectorConfig::refiner)) is set;
    /// the image refiner then starts from the integer peak instead.
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes its radius at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    pub center_of_mass: CenterOfMassConfig,
    /// What happens to a corner the image refiner
    /// ([`DetectorConfig::refiner`](crate::DetectorConfig::refiner)) rejects
    /// or does not converge on. Ignored when no image refiner is set.
    /// Default [`OnRefinerReject::Drop`], which serializes as an absent key
    /// so a default config stays readable by loaders that predate the field.
    #[serde(skip_serializing_if = "is_drop")]
    pub on_refiner_reject: OnRefinerReject,
}

fn is_drop(v: &OnRefinerReject) -> bool {
    *v == OnRefinerReject::Drop
}

/// What a ChESS detection does with a corner the image refiner rejects or
/// does not converge on (see [`ChessConfig::on_refiner_reject`]).
///
/// The image refiner rejects a peak whose patch it cannot fit — not a clear
/// saddle, a fit that leaves its window, a seed too close to the border. It
/// does not converge on a peak whose re-centred fit does not settle; that
/// corner gets the less accurate integer-grid fit, without a position
/// covariance. On a clean board both are rare; on a cluttered or blurred one
/// they include real corners the center of mass localizes. The Radon
/// detector always keeps such a corner at its peak-fit position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OnRefinerReject {
    /// Drop a rejected corner and keep a non-converged one at its
    /// integer-grid fit: every reported corner was localized by the image
    /// refiner.
    #[default]
    Drop,
    /// Give the corner its ChESS center-of-mass position (with that
    /// localizer's position covariance); a corner the center of mass cannot
    /// localize either is treated as under `Drop`. The corners the image
    /// refiner converges on are unchanged, so a detection returns the `Drop`
    /// corners, with the non-converged ones moved to their center-of-mass
    /// position, plus the rejected corners the center of mass localizes.
    ///
    /// The refiner then filters nothing: image noise and texture above
    /// [`DetectorConfig::threshold`](crate::DetectorConfig::threshold) stay,
    /// as they do without an image refiner, and nothing in the output marks
    /// them. On a noisy image raise the threshold; `Drop` removes only some
    /// of them.
    KeepCenterOfMass,
}
