// The derives of `DetectorConfig` name the type of its deprecated field in code
// of their own, which an attribute on the struct does not reach.
#![allow(deprecated)]

use box_image_pyramid::PyramidParams;
use chess_corners_core::{ChessParams, OrientationMethod, SaddlePointConfig};
use serde::{Deserialize, Serialize};

use crate::multiscale::CoarseToFineParams;
use crate::upscale::UpscaleConfig;
use crate::ChessError;

use super::{ChessConfig, ChessRing, ImageRefiner, MultiscaleConfig, OnRefinerReject};

// ---------------------------------------------------------------------------
// Detection params
// ---------------------------------------------------------------------------

/// Non-maximum-suppression and peak-clustering thresholds, in pixels of the
/// searched image. Tune them through [`DetectorConfig::with_detection`].
#[deprecated(
    since = "2.4.0",
    note = "3.0 fixes both values at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct DetectionParams {
    /// Non-maximum-suppression half-radius, in pixels
    /// (integer `>= 0`). Only the highest-response pixel within this radius
    /// is kept: reduce when corners are packed closer than `2·nms_radius`
    /// pixels, increase to suppress near-duplicates on blurry images. `0`
    /// turns suppression off and requires `min_cluster_size = 0`.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub nms_radius: u32,
    /// Minimum number of positive-response neighbours within the NMS
    /// window that a candidate must have to be accepted (integer `>= 0`,
    /// at most the window's `(2·nms_radius + 1)² − 1` neighbours).
    /// Increase to suppress isolated noise peaks, at the cost of possibly
    /// missing weak corners near image boundaries.
    pub min_cluster_size: u32,
}

impl Default for DetectionParams {
    fn default() -> Self {
        Self {
            nms_radius: ChessParams::DEFAULT_NMS_RADIUS,
            min_cluster_size: ChessParams::DEFAULT_MIN_CLUSTER_SIZE,
        }
    }
}

impl DetectionParams {
    /// Reject a cluster size larger than the window it is counted in: such
    /// a config accepts no candidate on any image.
    fn validate(self) -> Result<(), ChessError> {
        let side = 2 * u64::from(self.nms_radius) + 1;
        if u64::from(self.min_cluster_size) > side.saturating_mul(side) - 1 {
            return Err(ChessError::UnreachableClusterSize {
                nms_radius: self.nms_radius,
                min_cluster_size: self.min_cluster_size,
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DetectionStrategy
// ---------------------------------------------------------------------------

/// The detector and its settings. ChESS is the only one.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DetectionStrategy {
    /// The ChESS detector.
    Chess(ChessConfig),
}

impl Default for DetectionStrategy {
    fn default() -> Self {
        DetectionStrategy::Chess(ChessConfig::default())
    }
}

// ---------------------------------------------------------------------------
// DetectorConfig
// ---------------------------------------------------------------------------

/// High-level detection configuration.
///
/// Build one with a preset and tweak only the fields you need:
///
/// - [`fast`](DetectorConfig::fast), [`balanced`](DetectorConfig::balanced)
///   (the default) and [`thorough`](DetectorConfig::thorough) are the ChESS
///   detector at three levels. [Which config do I need?][guide] says which one an
///   image needs.
/// - [`chess`](DetectorConfig::chess) is the ChESS detector with its own
///   subpixel localizer and nothing else.
///
/// [guide]: https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need
///
/// The detector translates the config into the low-level [`ChessParams`]
/// consumed by `chess-corners-core` at the detection boundary.
///
/// # Common knobs
///
/// These fields are the primary surface for most callers:
///
/// - [`threshold`](DetectorConfig::threshold) — control how many corners are
///   returned: lower → more candidates, higher → fewer and stronger.
/// - [`multiscale`](DetectorConfig::multiscale) — search a half-resolution
///   copy first. On in [`fast`](DetectorConfig::fast), off (`SingleScale`)
///   in the other levels.
/// - [`upscale`](DetectorConfig::upscale) — pre-pipeline integer bilinear
///   upscaling for low-resolution inputs where corners have fewer than 5 px
///   of ring support. `Disabled` by default.
/// - [`refiner`](DetectorConfig::refiner) — an optional image refiner that
///   improves on the detector's own subpixel localizer. Every preset but
///   [`chess`](DetectorConfig::chess) sets the saddle-point one.
/// - [`orientation_method`](DetectorConfig::orientation_method) — how corner
///   axis orientations are estimated when building descriptors.
/// - [`strategy`](DetectorConfig::strategy) — what happens to a corner the
///   refiner rejects ([`ChessConfig::on_refiner_reject`]).
///
/// # Deserialization
///
/// An omitted key takes its value from [`DetectorConfig::default`], which is
/// [`balanced`](DetectorConfig::balanced), so `{}` is that config. In
/// particular an omitted `"refiner"` is the saddle-point refiner with radius 3,
/// and `"refiner": null` is none. An unknown key is an error that names it, at
/// every level of the tree; for a key of an older version the error says what
/// to do instead.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
// `remote` makes the derives inherent functions, which the trait
// implementations in `super::removed` wrap.
#[serde(remote = "Self", default, deny_unknown_fields)]
#[non_exhaustive]
pub struct DetectorConfig {
    /// The detector with its settings.
    pub strategy: DetectionStrategy,
    /// Acceptance threshold (`>= 0`): an absolute floor on the raw response
    /// `R = SR − DR − 16·MR`. A candidate is kept when `R` exceeds it.
    /// Useful floors run roughly `30..=300` depending on image contrast.
    /// The default is `60`, which suppresses texture while keeping
    /// well-formed corners; [`thorough`](Self::thorough) and
    /// [`chess`](Self::chess) use `30`, which also keeps faint ones.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub threshold: f32,
    /// Non-maximum-suppression and peak-clustering thresholds. See
    /// [`DetectionParams`].
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes both values at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    pub detection: DetectionParams,
    /// Coarse-to-fine multiscale configuration. `SingleScale` skips
    /// the pyramid entirely; `Pyramid` detects seeds on a coarse level and
    /// refines them into the base image. For a pyramid start from
    /// [`fast`](Self::fast).
    pub multiscale: MultiscaleConfig,
    /// Pre-pipeline integer bilinear upscaling for low-resolution inputs.
    /// `Disabled` skips the stage; `Fixed(k)` upscales by the unitless
    /// factor `k` in `{2, 3, 4}`. Output coordinates stay in input pixels,
    /// and [`refiner`](Self::refiner), when set, fits the input's own pixels.
    pub upscale: UpscaleConfig,
    /// Image-refinement stage, or `None` to keep every corner at the center of
    /// mass of the detector's response. See [`ImageRefiner`] for where a
    /// refiner starts and what it does with a corner it cannot refine. The
    /// default is the saddle-point refiner with radius 3.
    pub refiner: Option<ImageRefiner>,
    /// Orientation-fit method used when building corner descriptors, or
    /// `None` to skip the per-corner fit entirely. When `None`, every
    /// descriptor carries `axes: None`; positions and responses are
    /// unaffected. Skipping orientation is the cheaper path for consumers
    /// that derive board geometry themselves.
    pub orientation_method: Option<OrientationMethod>,
    /// Advanced tuning. Merge radius for cross-level and cross-seed
    /// duplicate suppression, in pixels of the input image, also under
    /// `upscale` (`>= 0`, default `3.0`). Any two final positions within this
    /// radius are merged into one corner: increase if you see duplicates of
    /// the same physical corner, decrease if distinct corners get merged.
    /// Boards with squares of about 3 px need a radius of half a square.
    /// `0` turns merging off.
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes it at 3 px: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub merge_radius: f32,
}

/// [`DetectorConfig::balanced`].
impl Default for DetectorConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

/// Largest saddle-point radius [`DetectorConfig::validate`] accepts. The
/// refiner's memory and set-up time grow with the square of the radius.
const MAX_SADDLE_POINT_RADIUS: i32 = 255;

/// The saddle-point refiner with a window of half-size `radius`.
fn saddle_point(radius: i32) -> ImageRefiner {
    let mut config = SaddlePointConfig::default();
    config.radius = radius;
    ImageRefiner::SaddlePoint(config)
}

impl DetectorConfig {
    /// ChESS seeded at half resolution: the fastest level on large images, for
    /// chessboard squares of 14 px and more, ChArUco squares of 80 px and more.
    ///
    /// Corners are found on a half-resolution copy of the image and refined at
    /// full resolution in a small window around each one, by the saddle-point
    /// refiner (radius 3).
    ///
    /// The gain is largest on images of several megapixels. On small images
    /// with many corners it can take longer than [`Self::balanced`]. An image
    /// whose shorter side is below 256 px has no room for the half-resolution
    /// level and is searched at full resolution.
    ///
    /// [Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)
    /// gives the accuracy and false corners of each level.
    ///
    /// ```
    /// use chess_corners::{Detector, DetectorConfig};
    ///
    /// let detector = Detector::new(DetectorConfig::fast())?;
    /// # Ok::<(), chess_corners::ChessError>(())
    /// ```
    pub fn fast() -> Self {
        Self {
            multiscale: MultiscaleConfig::pyramid(2, 128, 3),
            ..Self::balanced()
        }
    }

    /// ChESS at full resolution: the default level, for chessboard squares of
    /// 7 px and more, PuzzleBoard squares of 20 px and more, ChArUco squares of
    /// 40 px and more.
    ///
    /// Corners are found on the image as it is and refined by the saddle-point
    /// refiner (radius 3).
    ///
    /// The [`threshold`](Self::threshold) of `60` keeps out about half of the
    /// false corners that `30` gives on texture and on the edges of a board. On
    /// dim or blurred images it also costs the faintest corners;
    /// `.with_threshold(30.0)` brings them back.
    ///
    /// [Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)
    /// compares it with [`Self::fast`] and [`Self::thorough`].
    pub fn balanced() -> Self {
        Self {
            threshold: 60.0,
            refiner: Some(saddle_point(3)),
            ..Self::chess()
        }
    }

    /// ChESS at double resolution: the slowest level, for chessboard squares of
    /// 5 px and more, ChArUco squares of 20 px and more.
    ///
    /// Corners are found on a copy of the image upscaled 2× and refined on the
    /// image itself by the saddle-point refiner (radius 2, so that its window
    /// stays inside small squares). A corner the refiner rejects keeps its
    /// center-of-mass position ([`OnRefinerReject::KeepCenterOfMass`]).
    ///
    /// The [`threshold`](Self::threshold) is `30`, half that of
    /// [`Self::balanced`], so that small and faint corners are found. It
    /// then also reports small print, such as a caption on the board, and
    /// points on the board's edge: raise the threshold, or match the corners
    /// to the board's grid.
    ///
    /// The detector processes 4× the pixels of [`Self::balanced`]. It finds
    /// smaller squares; its positions are better only beside markers and dots,
    /// and on small squares. See
    /// [Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need).
    pub fn thorough() -> Self {
        Self {
            upscale: UpscaleConfig::Fixed(2),
            refiner: Some(saddle_point(2)),
            ..Self::chess()
        }
        .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass)
    }

    /// The ChESS detector alone: full resolution, every corner at the center
    /// of mass of the detector response, no image refiner, and a
    /// [`threshold`](Self::threshold) of `30`. [`Self::balanced`] is this
    /// preset plus the saddle-point refiner, at a threshold of `60`.
    pub fn chess() -> Self {
        Self {
            strategy: DetectionStrategy::Chess(ChessConfig::default()),
            threshold: 30.0,
            detection: DetectionParams::default(),
            multiscale: MultiscaleConfig::SingleScale,
            upscale: UpscaleConfig::Disabled,
            refiner: None,
            orientation_method: Some(OrientationMethod::default()),
            merge_radius: 3.0,
        }
    }

    /// Apply `f` to the settings of the ChESS detector
    /// ([`Self::strategy`]).
    pub fn with_chess<F: FnOnce(&mut ChessConfig)>(mut self, f: F) -> Self {
        let DetectionStrategy::Chess(chess) = &mut self.strategy;
        f(chess);
        self
    }

    /// Replace the acceptance [`threshold`](Self::threshold).
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }
    /// Replace the multiscale configuration.
    pub fn with_multiscale(mut self, multiscale: MultiscaleConfig) -> Self {
        self.multiscale = multiscale;
        self
    }
    /// Replace the upscale configuration.
    pub fn with_upscale(mut self, upscale: UpscaleConfig) -> Self {
        self.upscale = upscale;
        self
    }
    /// Run `refiner` as the image-refinement stage. See
    /// [`DetectorConfig::refiner`].
    pub fn with_refiner(mut self, refiner: ImageRefiner) -> Self {
        self.refiner = Some(refiner);
        self
    }
    /// Keep the detector's own subpixel localizer: no image refiner.
    pub fn without_refiner(mut self) -> Self {
        self.refiner = None;
        self
    }
    /// Replace the orientation-fit method used when building descriptors.
    pub fn with_orientation_method(mut self, method: OrientationMethod) -> Self {
        self.orientation_method = Some(method);
        self
    }
    /// Skip the per-corner orientation fit. Descriptors are still produced
    /// with subpixel positions and responses, but carry `axes: None`. Use
    /// this when you derive board geometry yourself and don't need the
    /// per-corner axes — it removes the dominant per-corner cost.
    pub fn without_orientation(mut self) -> Self {
        self.orientation_method = None;
        self
    }
    /// Replace the merge radius for cross-level duplicate suppression.
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes it at 3 px: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    pub fn with_merge_radius(mut self, radius: f32) -> Self {
        self.merge_radius = radius;
        self
    }

    /// Apply `f` to the [`DetectionParams`] (NMS / clustering thresholds) and
    /// return the updated config.
    #[deprecated(
        since = "2.4.0",
        note = "3.0 fixes both values at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more"
    )]
    pub fn with_detection<F: FnOnce(&mut DetectionParams)>(mut self, f: F) -> Self {
        f(&mut self.detection);
        self
    }

    /// Lower this config into the [`ChessParams`] consumed by the
    /// `chess-corners-core` response and detection stages. Use this when
    /// driving the core stage functions directly instead of through
    /// [`Detector`](crate::Detector). The image refiner
    /// ([`Self::refiner`]) is a separate stage and not part of the result.
    pub fn chess_params(&self) -> ChessParams {
        let DetectionStrategy::Chess(chess) = &self.strategy;
        let mut params = ChessParams::default();
        params.use_radius10 = matches!(chess.ring, ChessRing::Broad);
        params.threshold = self.threshold;
        params.nms_radius = self.detection.nms_radius;
        params.min_cluster_size = self.detection.min_cluster_size;
        params.center_of_mass = chess.center_of_mass;
        params.orientation_method = self.orientation_method;
        params
    }

    /// Check that the detector can run this config.
    ///
    /// [`Detector::new`](crate::Detector::new) and
    /// [`Detector::set_config`](crate::Detector::set_config) call it; call it
    /// yourself to check a config, for example one read from JSON, before
    /// building a detector. Setters, builders and deserialization accept
    /// any value of the right type.
    ///
    /// ```
    /// use chess_corners::{ChessError, DetectorConfig, UpscaleConfig};
    ///
    /// let cfg = DetectorConfig::balanced().with_upscale(UpscaleConfig::fixed(5));
    /// assert!(matches!(cfg.validate(), Err(ChessError::Upscale(_))));
    /// ```
    ///
    /// # Errors
    ///
    /// - [`ChessError::InvalidThreshold`] when [`Self::threshold`] is
    ///   negative or not finite.
    /// - [`ChessError::UnreachableClusterSize`] when
    ///   [`DetectionParams::min_cluster_size`] exceeds the
    ///   `(2·nms_radius + 1)² − 1` neighbours there are to count.
    /// - [`ChessError::ZeroPyramidLevels`] for a [`MultiscaleConfig::Pyramid`]
    ///   with `levels = 0`.
    /// - [`ChessError::Upscale`] for an upscale factor outside `{2, 3, 4}`.
    /// - [`ChessError::InvalidMergeRadius`] when [`Self::merge_radius`] is
    ///   negative or not finite.
    /// - [`ChessError::InvalidCenterOfMassRadius`] for a negative
    ///   [`ChessConfig::center_of_mass`] radius.
    /// - [`ChessError::InvalidSaddlePointRadius`] for a saddle-point radius
    ///   outside `1..=255`, and [`ChessError::InvalidSaddlePointValue`] for another
    ///   [`SaddlePointConfig`](crate::SaddlePointConfig) value that is
    ///   negative or not finite.
    pub fn validate(&self) -> Result<(), ChessError> {
        let non_negative = |v: f32| v.is_finite() && v >= 0.0;

        if !non_negative(self.threshold) {
            return Err(ChessError::InvalidThreshold(self.threshold));
        }
        let DetectionStrategy::Chess(chess) = self.strategy;
        if chess.center_of_mass.radius < 0 {
            return Err(ChessError::InvalidCenterOfMassRadius(
                chess.center_of_mass.radius,
            ));
        }
        self.detection.validate()?;
        if matches!(self.multiscale, MultiscaleConfig::Pyramid { levels: 0, .. }) {
            return Err(ChessError::ZeroPyramidLevels);
        }
        self.upscale.validate()?;
        if !non_negative(self.merge_radius) {
            return Err(ChessError::InvalidMergeRadius(self.merge_radius));
        }
        if let Some(ImageRefiner::SaddlePoint(saddle)) = self.refiner {
            if !(1..=MAX_SADDLE_POINT_RADIUS).contains(&saddle.radius) {
                return Err(ChessError::InvalidSaddlePointRadius(saddle.radius));
            }
            for (field, value) in [
                ("det_margin", saddle.det_margin),
                ("max_offset", saddle.max_offset),
                ("min_abs_det", saddle.min_abs_det),
            ] {
                if !non_negative(value) {
                    return Err(ChessError::InvalidSaddlePointValue { field, value });
                }
            }
        }
        Ok(())
    }

    /// Lower this config into the [`CoarseToFineParams`] that drive the
    /// multiscale pipeline. Returns `None` when [`Self::multiscale`]
    /// is [`MultiscaleConfig::SingleScale`].
    pub(crate) fn coarse_to_fine_params(&self) -> Option<CoarseToFineParams> {
        let MultiscaleConfig::Pyramid {
            levels,
            min_size,
            refinement_radius,
        } = self.multiscale
        else {
            return None;
        };
        let mut cfg = CoarseToFineParams::default();
        let mut pyramid = PyramidParams::default();
        pyramid.num_levels = levels;
        pyramid.min_size = min_size;
        cfg.pyramid = pyramid;
        cfg.refinement_radius = refinement_radius;
        Some(cfg)
    }
}
