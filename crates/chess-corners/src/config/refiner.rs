use chess_corners_core::SaddlePointConfig;
use serde::{Deserialize, Serialize};

/// The optional image-refinement stage
/// ([`DetectorConfig::refiner`](crate::DetectorConfig::refiner)).
///
/// Without it, every corner lies at the center of mass of the detector's
/// response
/// ([`ChessConfig::center_of_mass`](crate::ChessConfig::center_of_mass)).
/// An image refiner replaces the center of mass: it starts from the
/// integer response peak and reads only the input image around it. A corner
/// it rejects is dropped unless
/// [`ChessConfig::on_refiner_reject`](crate::ChessConfig::on_refiner_reject)
/// keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageRefiner {
    /// Quadratic surface fit to the image patch at the saddle point,
    /// re-centred until it converges. Usually more accurate than the
    /// center of mass, most of all under lens blur and board
    /// rotation; on cells of about 4 px its fit window spans the
    /// neighbouring corners.
    SaddlePoint(SaddlePointConfig),
}

impl ImageRefiner {
    /// Saddle-point refinement with default tuning: a window of radius 2.
    /// [`DetectorConfig::fast`](crate::DetectorConfig::fast) and
    /// [`DetectorConfig::balanced`](crate::DetectorConfig::balanced) use 3.
    pub fn saddle_point() -> Self {
        Self::SaddlePoint(SaddlePointConfig::default())
    }
}
