use box_image_pyramid::PyramidParams;
use chess_corners_core::{ChessParams, OrientationMethod, RadonDetectorParams, SaddlePointConfig};
use serde::{Deserialize, Serialize};

use crate::multiscale::CoarseToFineParams;
use crate::upscale::UpscaleConfig;
use crate::ChessError;

use super::{
    ChessConfig, ChessRing, ImageRefiner, MultiscaleConfig, OnRefinerReject, RadonConfig,
    Uncertainty,
};

// ---------------------------------------------------------------------------
// Shared detection params
// ---------------------------------------------------------------------------

/// Shared non-maximum-suppression and peak-clustering thresholds.
///
/// These two knobs have identical meaning for the ChESS and Radon
/// detectors, so they live once at the [`DetectorConfig`] level rather
/// than being duplicated inside each strategy config. Both are expressed
/// in the detector's working-resolution pixels (for Radon, that is after
/// `image_upsample`). Tune them through
/// [`DetectorConfig::with_detection`].
///
/// The defaults match the ChESS presets; the Radon presets raise
/// `nms_radius` to `4` to suit the wider Radon response peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct DetectionParams {
    /// Non-maximum-suppression half-radius, in working-resolution pixels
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
        // Matches the ChESS presets, `DetectorConfig::default()` included.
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

/// Top-level detector dispatch. Selects between the ChESS kernel
/// pipeline and the Radon whole-image detector. The chosen variant
/// carries all detector-specific tuning; settings that don't apply to
/// the active detector are simply unreachable, so the type system
/// enforces correctness instead of silently ignoring fields.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DetectionStrategy {
    /// ChESS kernel detection with optional coarse-to-fine multiscale.
    Chess(ChessConfig),
    /// Whole-image Radon (Duda-Frese) detection.
    Radon(RadonConfig),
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
///   detector at three speed/accuracy levels. A slower level finds smaller
///   squares; it does not place corners more accurately.
/// - [`chess`](DetectorConfig::chess) is the ChESS detector with its own
///   subpixel localizer and nothing else.
/// - [`radon`](DetectorConfig::radon) and
///   [`radon_multiscale`](DetectorConfig::radon_multiscale) are the Radon
///   detector.
///
/// The detector translates the config into the low-level [`ChessParams`] /
/// [`RadonDetectorParams`] consumed by `chess-corners-core` at the detection
/// boundary.
///
/// # Common knobs
///
/// These fields are the primary surface for most callers:
///
/// - [`strategy`](DetectorConfig::strategy) — choose ChESS or Radon and
///   configure its parameters.
/// - [`threshold`](DetectorConfig::threshold) — control how many corners are
///   returned: lower → more candidates, higher → fewer and stronger. ChESS
///   reads it as an absolute response floor; Radon as a fraction of the
///   per-frame maximum.
/// - [`multiscale`](DetectorConfig::multiscale) — enable coarse-to-fine
///   pyramid detection (`Pyramid`) or keep it off (`SingleScale`).
/// - [`upscale`](DetectorConfig::upscale) — pre-pipeline integer bilinear
///   upscaling for low-resolution inputs where corners have fewer than 5 px
///   of ring support. `Disabled` by default.
/// - [`refiner`](DetectorConfig::refiner) — an optional image refiner that
///   improves on the detector's own subpixel localizer. Every preset but
///   [`chess`](DetectorConfig::chess) sets the saddle-point one.
/// - [`orientation_method`](DetectorConfig::orientation_method) — how corner
///   axis orientations are estimated when building descriptors.
/// - [`uncertainty`](DetectorConfig::uncertainty) — whether each corner
///   reports a position covariance, and the image noise level behind it.
///
/// # Advanced tuning
///
/// - [`detection`](DetectorConfig::detection) — shared NMS / clustering
///   thresholds applied by both strategies. See [`DetectionParams`].
/// - [`merge_radius`](DetectorConfig::merge_radius) — duplicate-suppression
///   radius across pyramid levels. See the field docs below.
///
/// # Deserialization
///
/// An omitted key takes its value from [`DetectorConfig::default`], which is
/// [`balanced`](DetectorConfig::balanced), so `{}` is that config. In
/// particular an omitted `"refiner"` is the saddle-point refiner with radius 3,
/// and `"refiner": null` is none. An unknown key is an error that names it, at
/// every level of the tree.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct DetectorConfig {
    /// Detector dispatch: ChESS or Radon, each carrying its own tuning.
    pub strategy: DetectionStrategy,
    /// Detector acceptance threshold (`>= 0`).
    ///
    /// ChESS reads it as an absolute floor on the raw response
    /// `R = SR − DR − 16·MR`: a candidate is kept when `R` exceeds it.
    /// Useful floors run roughly `30..=300` depending on image contrast;
    /// the default is `30`, which suppresses texture noise while keeping
    /// well-formed corners.
    /// Radon reads it as a fraction in `[0.0, 1.0]` of the per-frame
    /// maximum response, because Radon's `(max − min)²` score scales
    /// with image size and has no portable absolute scale. On the
    /// coarse-to-fine path the maximum is that of the strongest corner
    /// found across the refinement windows.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub threshold: f32,
    /// Shared non-maximum-suppression and peak-clustering thresholds.
    /// Honoured by both strategies. See [`DetectionParams`].
    pub detection: DetectionParams,
    /// Coarse-to-fine multiscale configuration. `SingleScale` skips
    /// the pyramid entirely; `Pyramid` detects seeds on a coarse level and
    /// refines them into the base image. Honoured by both strategies.
    pub multiscale: MultiscaleConfig,
    /// Pre-pipeline integer bilinear upscaling for low-resolution inputs.
    /// `Disabled` skips the stage; `Fixed(k)` upscales by the unitless
    /// factor `k` in `{2, 3, 4}`. Output coordinates stay in input pixels,
    /// and [`refiner`](Self::refiner), when set, fits the input's own pixels.
    pub upscale: UpscaleConfig,
    /// Image-refinement stage, or `None` to keep the detector's own subpixel
    /// localizer: ChESS's center of mass, Radon's peak fit. See
    /// [`ImageRefiner`] for where a refiner starts on each detector and what
    /// it does with a corner it cannot refine. The default is the saddle-point
    /// refiner with radius 3.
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
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub merge_radius: f32,
    /// Which position uncertainty each corner reports in
    /// [`position_covariance`](crate::CornerDescriptor::position_covariance),
    /// and the image noise level that expresses it in px². See
    /// [`Uncertainty`]; [`Uncertainty::Off`] (the default) reports none and
    /// makes no noise estimate.
    pub uncertainty: Uncertainty,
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
    /// ChESS seeded at half resolution: the fastest level, for squares of
    /// about 14 px and up.
    ///
    /// Corners are found on a half-resolution copy of the image and refined at
    /// full resolution in a small window around each one, by the saddle-point
    /// refiner (radius 3).
    ///
    /// - **Finds:** at least 99% of the corners of a synthetic chessboard with
    ///   squares of 14 px or more, sharp or blurred (Gaussian σ 1.5 px), at
    ///   every tested pose. ChArUco boards need larger squares, because the
    ///   marker border falls inside the detector's sampling ring: on real ones
    ///   it finds 98%, 82%, 5% and 3% of the corners at squares of 87, 43, 22
    ///   and 11 px. For ChArUco squares below about 80 px use
    ///   [`Self::balanced`].
    /// - **Position error:** about 0.014 px RMS per axis on sharp synthetic
    ///   boards and 0.025 px under that blur, as [`Self::balanced`].
    /// - **Cost:** the detector scans a quarter of the pixels, plus the
    ///   windows. An image whose shorter side is below 256 px has no room for
    ///   the half-resolution level and is searched at full resolution. On busy
    ///   texture without a board it reports about a tenth of the false corners
    ///   of [`Self::balanced`].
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
            refiner: Some(saddle_point(3)),
            ..Self::chess()
        }
    }

    /// ChESS at full resolution: the default level, for squares of about 7 px
    /// and up.
    ///
    /// Corners are found on the image as it is and refined by the saddle-point
    /// refiner (radius 3).
    ///
    /// - **Finds:** at least 99% of the corners of a synthetic chessboard with
    ///   squares of 7 px or more, sharp or blurred (Gaussian σ 1.5 px), at
    ///   every tested pose. ChArUco boards need larger squares, because the
    ///   marker border falls inside the detector's sampling ring: on real ones
    ///   it finds 99%, 100%, 82% and 3% of the corners at squares of 87, 43,
    ///   22 and 11 px.
    /// - **Position error:** about 0.014 px RMS per axis on sharp synthetic
    ///   boards and 0.025 px under that blur.
    /// - **Cost:** the detector scans every pixel once.
    pub fn balanced() -> Self {
        Self {
            refiner: Some(saddle_point(3)),
            ..Self::chess()
        }
    }

    /// ChESS at double resolution: the slowest level, for squares of about
    /// 5 px and up.
    ///
    /// Corners are found on a copy of the image upscaled 2× and refined on the
    /// image itself by the saddle-point refiner (radius 2, so that its window
    /// stays inside small squares). A corner the refiner rejects keeps its
    /// center-of-mass position ([`OnRefinerReject::KeepCenterOfMass`]) and has
    /// no position covariance.
    ///
    /// - **Finds:** at least 99% of the corners of a synthetic chessboard with
    ///   squares of 5 px or more, sharp or blurred (Gaussian σ 1.5 px), at
    ///   every tested pose. ChArUco boards need larger squares, because the
    ///   marker border falls inside the detector's sampling ring: on real ones
    ///   it finds 96%, 100%, 100% and 80% of the corners at squares of 87, 43,
    ///   22 and 11 px.
    /// - **Position error:** about 0.014 px RMS per axis on sharp synthetic
    ///   boards and 0.035 px under that blur. On squares the other levels
    ///   find, it is no more accurate than they are.
    /// - **Cost:** the detector processes 4× the pixels of
    ///   [`Self::balanced`], and on busy texture without a board it reports
    ///   about 2.5 times the false corners.
    pub fn thorough() -> Self {
        Self {
            upscale: UpscaleConfig::Fixed(2),
            refiner: Some(saddle_point(2)),
            ..Self::chess()
        }
        .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass)
    }

    /// The ChESS detector alone: full resolution, every corner at the center
    /// of mass of the detector response, no image refiner. [`Self::balanced`]
    /// is this preset plus the saddle-point refiner.
    pub fn chess() -> Self {
        Self {
            strategy: DetectionStrategy::Chess(ChessConfig::default()),
            // Absolute floor on the ChESS response: suppresses texture
            // noise while keeping well-formed corners. See the field doc.
            threshold: 30.0,
            detection: DetectionParams::default(),
            multiscale: MultiscaleConfig::SingleScale,
            upscale: UpscaleConfig::Disabled,
            refiner: None,
            orientation_method: Some(OrientationMethod::default()),
            merge_radius: 3.0,
            uncertainty: Uncertainty::default(),
        }
    }

    /// Three-level coarse-to-fine ChESS preset without an image refiner.
    #[deprecated(
        since = "2.2.0",
        note = "use `DetectorConfig::balanced()`, or `DetectorConfig::fast()` for chessboards with \
                squares of 14 px or more; to keep this exact config, use \
                `DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default())`"
    )]
    pub fn chess_multiscale() -> Self {
        Self {
            multiscale: MultiscaleConfig::pyramid_default(),
            ..Self::chess()
        }
    }

    /// Whole-image Radon detector preset, with the saddle-point refiner at its
    /// default radius (2). A corner the refiner does not converge on keeps its
    /// peak-fit position, so the refiner loses no corner. The position error on
    /// synthetic chessboards with squares of 8 px or more is about 0.014 px RMS
    /// per axis, and 0.031 px under Gaussian blur of σ 1.5 px.
    /// Single-scale; use [`Self::radon_multiscale`] for coarse-to-fine
    /// Radon detection on larger frames.
    pub fn radon() -> Self {
        Self {
            strategy: DetectionStrategy::Radon(RadonConfig::default()),
            threshold: RadonDetectorParams::DEFAULT_THRESHOLD_REL,
            detection: DetectionParams {
                nms_radius: RadonDetectorParams::DEFAULT_NMS_RADIUS,
                min_cluster_size: RadonDetectorParams::DEFAULT_MIN_CLUSTER_SIZE,
            },
            refiner: Some(ImageRefiner::saddle_point()),
            ..Self::chess()
        }
    }

    /// Two-level coarse-to-fine Radon preset. Measure against
    /// [`Self::radon`] on your target frame sizes; this preset trades more
    /// configuration machinery for less full-resolution detector work on
    /// large frames.
    ///
    /// It seeds at half resolution and no lower: a Radon peak on the coarse
    /// level can sit up to its ray length off the corner, and that ray covers
    /// twice as many input pixels per extra level. At quarter resolution the
    /// offset outgrows the refinement window, and boards whose cells hold
    /// fine detail (ChArUco markers) no longer show their corners at all.
    pub fn radon_multiscale() -> Self {
        Self {
            multiscale: MultiscaleConfig::pyramid(2, 128, 3),
            ..Self::radon()
        }
    }

    /// Set the active strategy to ChESS and apply `f` to the nested config.
    /// If the current strategy is already ChESS, mutate it in place.
    /// Otherwise, replace the strategy with [`ChessConfig::default`] and apply `f`.
    ///
    /// Top-level fields (threshold, multiscale, upscale, refiner,
    /// orientation_method, merge_radius) are untouched. When switching
    /// strategies, prefer the
    /// preset constructors — ChESS reads `threshold` as an absolute response
    /// floor, Radon as a fraction of the per-frame maximum.
    pub fn with_chess<F: FnOnce(&mut ChessConfig)>(mut self, f: F) -> Self {
        let mut chess = match self.strategy {
            DetectionStrategy::Chess(c) => c,
            DetectionStrategy::Radon(_) => ChessConfig::default(),
        };
        f(&mut chess);
        self.strategy = DetectionStrategy::Chess(chess);
        self
    }

    /// Mirror of [`Self::with_chess`] for the Radon strategy.
    ///
    /// Start from [`Self::radon`], or set a fraction with
    /// [`Self::with_threshold`] too: a ChESS config's absolute threshold is
    /// kept and, above `1`, rejected by [`Self::validate`].
    pub fn with_radon<F: FnOnce(&mut RadonConfig)>(mut self, f: F) -> Self {
        let mut radon = match self.strategy {
            DetectionStrategy::Radon(r) => r,
            DetectionStrategy::Chess(_) => RadonConfig::default(),
        };
        f(&mut radon);
        self.strategy = DetectionStrategy::Radon(radon);
        self
    }

    /// Replace the acceptance threshold. See [`DetectorConfig::threshold`]
    /// for the per-detector interpretation.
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
    pub fn with_merge_radius(mut self, radius: f32) -> Self {
        self.merge_radius = radius;
        self
    }
    /// Select which position uncertainty each corner reports, and its
    /// noise level. See [`DetectorConfig::uncertainty`].
    pub fn with_uncertainty(mut self, uncertainty: Uncertainty) -> Self {
        self.uncertainty = uncertainty;
        self
    }

    /// Apply `f` to the shared [`DetectionParams`] (NMS / clustering
    /// thresholds honoured by both strategies) and return the updated
    /// config.
    pub fn with_detection<F: FnOnce(&mut DetectionParams)>(mut self, f: F) -> Self {
        f(&mut self.detection);
        self
    }

    /// Lower this config into the [`ChessParams`] consumed by the
    /// `chess-corners-core` response and detection stages. Use this when
    /// driving the core stage functions directly instead of through
    /// [`Detector`](crate::Detector). Only meaningful when
    /// [`Self::strategy`] is the ChESS variant. The image refiner
    /// ([`Self::refiner`]) is a separate stage and not part of the result.
    ///
    /// When the active strategy is [`DetectionStrategy::Radon`], the
    /// ChESS-specific fields fall back to their [`ChessParams::default()`]
    /// values; callers should route through
    /// [`Self::radon_detector_params`] instead.
    pub fn chess_params(&self) -> ChessParams {
        let mut params = ChessParams::default();
        params.nms_radius = self.detection.nms_radius;
        params.min_cluster_size = self.detection.min_cluster_size;
        if let DetectionStrategy::Chess(chess) = &self.strategy {
            params.use_radius10 = matches!(chess.ring, ChessRing::Broad);
            params.center_of_mass = chess.center_of_mass;
        }
        // ChESS interprets `threshold` as an absolute floor on the raw response.
        params.threshold = self.threshold;
        params.orientation_method = self.orientation_method;
        params
    }

    /// Lower this config into the [`RadonDetectorParams`] consumed by the
    /// `chess-corners-core` Radon response and detection stages. Use this
    /// when driving the core stage functions directly instead of through
    /// [`Detector`](crate::Detector). Only meaningful when
    /// [`Self::strategy`] is the Radon variant.
    ///
    /// When the active strategy is [`DetectionStrategy::Chess`], the
    /// Radon-specific fields fall back to their
    /// [`RadonDetectorParams::default()`] values; callers should route
    /// through [`Self::chess_params`] instead.
    pub fn radon_detector_params(&self) -> RadonDetectorParams {
        let mut params = RadonDetectorParams::default();
        params.nms_radius = self.detection.nms_radius;
        params.min_cluster_size = self.detection.min_cluster_size;
        if let DetectionStrategy::Radon(radon) = &self.strategy {
            params.ray_radius = radon.ray_radius;
            params.image_upsample = radon.image_upsample;
            params.response_blur_radius = radon.response_blur_radius;
            params.peak_fit = radon.peak_fit;
        }
        // Radon interprets `threshold` as a fraction of the per-frame maximum.
        params.threshold_rel = self.threshold;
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
    /// Only the active strategy is checked, and values documented as clamped
    /// ([`RadonConfig::image_upsample`], [`RadonConfig::ray_radius`]) are
    /// accepted.
    ///
    /// ```
    /// use chess_corners::{ChessError, DetectorConfig};
    ///
    /// // The ChESS preset's threshold is an absolute response floor.
    /// let cfg = DetectorConfig::chess().with_radon(|r| r.ray_radius = 6);
    /// assert!(matches!(
    ///     cfg.validate(),
    ///     Err(ChessError::RadonThresholdAboveOne(_))
    /// ));
    /// assert!(cfg.with_threshold(0.28).validate().is_ok());
    /// ```
    ///
    /// # Errors
    ///
    /// - [`ChessError::InvalidThreshold`] when [`Self::threshold`] is
    ///   negative or not finite.
    /// - [`ChessError::RadonThresholdAboveOne`] when it exceeds `1` under the
    ///   Radon strategy.
    /// - [`ChessError::UnreachableClusterSize`] when
    ///   [`DetectionParams::min_cluster_size`] exceeds the
    ///   `(2·nms_radius + 1)² − 1` neighbours there are to count.
    /// - [`ChessError::ZeroPyramidLevels`] for a [`MultiscaleConfig::Pyramid`]
    ///   with `levels = 0`.
    /// - [`ChessError::Upscale`] for an upscale factor outside `{2, 3, 4}`.
    /// - [`ChessError::InvalidMergeRadius`] when [`Self::merge_radius`] is
    ///   negative or not finite.
    /// - [`ChessError::InvalidCenterOfMassRadius`] for a negative
    ///   [`ChessConfig::center_of_mass`] radius under the ChESS strategy.
    /// - [`ChessError::InvalidSaddlePointRadius`] for a saddle-point radius
    ///   outside `1..=255`, and [`ChessError::InvalidSaddlePointValue`] for another
    ///   [`SaddlePointConfig`](crate::SaddlePointConfig) value that is
    ///   negative or not finite.
    /// - [`ChessError::InvalidNoiseSigma`] for a known noise level
    ///   ([`NoiseLevel::Known`](crate::NoiseLevel::Known)) that is negative
    ///   or not finite.
    pub fn validate(&self) -> Result<(), ChessError> {
        let non_negative = |v: f32| v.is_finite() && v >= 0.0;

        if !non_negative(self.threshold) {
            return Err(ChessError::InvalidThreshold(self.threshold));
        }
        match self.strategy {
            DetectionStrategy::Chess(chess) => {
                let radius = chess.center_of_mass.radius;
                if radius < 0 {
                    return Err(ChessError::InvalidCenterOfMassRadius(radius));
                }
            }
            DetectionStrategy::Radon(_) => {
                if self.threshold > 1.0 {
                    return Err(ChessError::RadonThresholdAboveOne(self.threshold));
                }
            }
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
        self.uncertainty.validate()
    }

    /// Lower this config into the [`CoarseToFineParams`] that drive the
    /// multiscale pipeline. Returns `None` when [`Self::multiscale`]
    /// is [`MultiscaleConfig::SingleScale`]. Both ChESS and Radon honour
    /// the same top-level multiscale settings. Use this when composing
    /// the multiscale stages directly instead of through
    /// [`Detector`](crate::Detector).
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
