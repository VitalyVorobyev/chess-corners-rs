// The settings that become constants keep working until 3.0.
#![allow(deprecated)]

use serde::{Deserialize, Serialize};

/// Coarse-to-fine multiscale configuration.
///
/// JSON shape mirrors [`crate::UpscaleConfig`]:
///
/// - `"single_scale"` — run the detector once on the full image.
/// - `{ "pyramid": { "levels": 3, "min_size": 128, "refinement_radius": 3 } }`
///   — build an image pyramid, detect seeds on the coarsest level, and
///   refine each seed into the base image.
///
/// The three numbers become constants in 3.0. To search a pyramid, start from
/// [`DetectorConfig::fast`](crate::DetectorConfig::fast).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum MultiscaleConfig {
    /// Single-scale detection (no pyramid).
    #[default]
    SingleScale,
    /// Coarse-to-fine pyramid detection.
    // JSON needs all three keys to switch the pyramid on, so its schema must
    // not mark them deprecated.
    Pyramid {
        /// Number of pyramid levels (integer `>= 1`, at most 255). Level 0
        /// is the base image; each subsequent level is a 2× box-filter
        /// downsample.
        #[deprecated(
            since = "2.4.0",
            note = "3.0 fixes it at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more; for one level use `MultiscaleConfig::SingleScale`"
        )]
        #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
        #[cfg_attr(feature = "schemars", schemars(extend("deprecated" = false)))]
        levels: u8,
        /// Minimum short-edge length of a pyramid level, in pixels. The
        /// pyramid stops once the next level would fall below this size.
        /// An image with no room for a second level is detected at full
        /// resolution, as under `SingleScale`.
        #[deprecated(
            since = "2.4.0",
            note = "3.0 fixes it at 128: where another value finds more corners on real images, it adds false ones, or another preset finds more"
        )]
        #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
        #[cfg_attr(feature = "schemars", schemars(extend("deprecated" = false)))]
        min_size: usize,
        /// ROI half-radius at the coarse level used to refine each seed
        /// into the base image, in coarse-level pixels (integer `>= 0`).
        /// Small values are raised to keep a few base-image pixels of search
        /// around the seed.
        #[deprecated(
            since = "2.4.0",
            note = "3.0 fixes it at 3: where another value finds more corners on real images, it adds false ones, or another preset finds more"
        )]
        #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
        #[cfg_attr(feature = "schemars", schemars(extend("deprecated" = false)))]
        refinement_radius: u32,
    },
}

impl MultiscaleConfig {
    /// Three-level pyramid with library defaults (`min_size = 128`, `refinement_radius = 3`).
    /// It seeds at quarter resolution, one level below the presets that use a
    /// pyramid ([`crate::DetectorConfig::fast`],
    /// [`crate::DetectorConfig::radon_multiscale`]), and misses smaller squares.
    #[deprecated(
        since = "2.4.0",
        note = "start from `DetectorConfig::fast()`, which searches a pyramid of two levels"
    )]
    pub const fn pyramid_default() -> Self {
        Self::Pyramid {
            levels: 3,
            min_size: 128,
            refinement_radius: 3,
        }
    }
    /// Pyramid with caller-supplied parameters.
    #[deprecated(
        since = "2.4.0",
        note = "start from `DetectorConfig::fast()`, which searches a pyramid of two levels; for one level use `MultiscaleConfig::SingleScale`"
    )]
    pub const fn pyramid(levels: u8, min_size: usize, refinement_radius: u32) -> Self {
        Self::Pyramid {
            levels,
            min_size,
            refinement_radius,
        }
    }
}
