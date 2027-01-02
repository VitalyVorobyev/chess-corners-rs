mod removed;

#[cfg(test)]
mod tests;

use chess_corners_core::OrientationMethod;
use serde::{Deserialize, Serialize};

use crate::ChessError;

/// What to detect, and how.
///
/// Start from a preset and change the fields your images need:
///
/// - [`fast`](DetectorConfig::fast), [`balanced`](DetectorConfig::balanced)
///   (the default) and [`thorough`](DetectorConfig::thorough) search at half,
///   full and double resolution. [Which config do I need?][guide] says which
///   one an image needs.
/// - [`threshold`](DetectorConfig::threshold): lower it to get fainter
///   corners, raise it to get fewer false ones.
/// - [`scale`](DetectorConfig::scale): raise it for small squares.
/// - [`refiner`](DetectorConfig::refiner): make its radius smaller when
///   something else, such as a marker, lies close to the corners.
/// - [`orientation`](DetectorConfig::orientation): choose the accurate fit of
///   the axes, or none.
///
/// ```
/// use chess_corners::{DetectorConfig, SaddlePoint};
///
/// let cfg = DetectorConfig::balanced()
///     .with_threshold(100.0)
///     .with_refiner(SaddlePoint::new(2))
///     .without_orientation();
/// ```
///
/// [guide]: https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need
///
/// # Deserialization
///
/// An omitted key takes its value from [`DetectorConfig::default`], so `{}` is
/// [`balanced`](DetectorConfig::balanced). In particular an omitted `"refiner"`
/// is the default refiner, and `"refiner": null` is none. An unknown key is an
/// error that names it; for a key of an older version the error says what to do
/// instead.
///
/// Two ways of storing a config lose part of this:
///
/// - A format without null, such as TOML, omits a field that is `None`. It reads
///   back as the default refiner or orientation.
/// - Inside a struct with `#[serde(flatten)]` an unknown key is no error, so a
///   misspelt key or one of an older version has no effect. Give the config a
///   key of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "schemars",
    derive(schemars::JsonSchema),
    schemars(default, deny_unknown_fields)
)]
#[non_exhaustive]
pub struct DetectorConfig {
    /// Acceptance threshold (`>= 0`): an absolute floor on the raw response
    /// `R = SR − DR − 16·MR`. A candidate is kept when `R` exceeds it.
    /// Useful floors run roughly `30..=300` depending on image contrast:
    /// `30` keeps faint corners, `60` finds fewer false ones on texture.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub threshold: f32,
    /// Resolution at which corners are searched, relative to the input.
    /// Positions are in input pixels at every scale, and
    /// [`refiner`](Self::refiner), when set, fits the input's own pixels.
    pub scale: SearchScale,
    /// The image refiner that places each corner, or `None` to keep every
    /// corner at the center of mass of the detector's response.
    pub refiner: Option<ImageRefiner>,
    /// How the directions of the two grid axes are fitted at each corner, or
    /// `None` to skip the fit. Every descriptor then carries `axes: None`;
    /// positions and responses are unaffected. The fit is the largest cost per
    /// corner, so skip it when you do not use the axes.
    pub orientation: Option<OrientationMethod>,
}

/// Resolution at which corners are searched, relative to the input image
/// ([`DetectorConfig::scale`]).
///
/// The ChESS ring has a radius of 5 pixels, and a square must be larger than
/// that to be seen. A higher resolution finds smaller squares and costs time in
/// proportion to its pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SearchScale {
    /// Search a half-resolution copy, then the full resolution in a small
    /// window around each corner found there. An image whose shorter side is
    /// below 256 px is searched as by [`Full`](Self::Full).
    Half,
    /// Search the image as it is.
    #[default]
    Full,
    /// Search a copy enlarged 2 times.
    Double,
    /// Search a copy enlarged 3 times.
    Triple,
    /// Search a copy enlarged 4 times.
    Quadruple,
}

impl SearchScale {
    /// How many times the searched image is enlarged.
    pub(crate) fn upscale(self) -> u32 {
        match self {
            Self::Half | Self::Full => 1,
            Self::Double => 2,
            Self::Triple => 3,
            Self::Quadruple => 4,
        }
    }
}

/// A method that places a corner on the input image, more accurately than the
/// center of mass of the detector's response ([`DetectorConfig::refiner`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageRefiner {
    /// The saddle point of a quadratic surface fitted to the pixels around the
    /// corner.
    SaddlePoint(SaddlePoint),
}

/// The saddle-point refiner.
///
/// It fits a quadratic surface to a square patch of the image and moves the
/// patch until the surface's saddle point lies at its centre.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SaddlePoint {
    /// Half-size of the patch in input pixels (`1..=255`): the patch has
    /// `2·radius + 1` pixels on a side and must hold the corner and nothing
    /// else. `3` suits plain boards, `2` small squares, and `1` sharp ChArUco
    /// boards with squares below about 18 px, whose markers lie inside a larger
    /// patch. A larger patch averages out more noise and blur.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = 255)))]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub radius: i32,
    /// What happens to a corner the refiner cannot place.
    #[serde(default)]
    pub on_reject: OnReject,
}

impl SaddlePoint {
    /// A refiner with patches of half-size `radius` (`1..=255`) that drops the
    /// corners it rejects.
    pub fn new(radius: i32) -> Self {
        Self {
            radius,
            on_reject: OnReject::Drop,
        }
    }

    /// Replace [`on_reject`](Self::on_reject).
    pub fn with_on_reject(mut self, on_reject: OnReject) -> Self {
        self.on_reject = on_reject;
        self
    }
}

impl From<SaddlePoint> for ImageRefiner {
    fn from(refiner: SaddlePoint) -> Self {
        Self::SaddlePoint(refiner)
    }
}

/// What happens to a corner the image refiner rejects or does not converge on
/// ([`SaddlePoint::on_reject`]).
///
/// The refiner rejects a corner when the patch around it is not a clear saddle,
/// when the saddle lies more than 1.5 px away, or when the patch leaves the
/// image. It does not converge when moving the patch does not settle; that
/// corner has the less accurate position of the first fit. On a clean board
/// both are rare; on a cluttered or blurred one they include real corners that
/// the center of mass can place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OnReject {
    /// Drop a rejected corner, and keep a non-converged one at its first fit.
    #[default]
    Drop,
    /// Give both kinds of corner their center-of-mass position.
    ///
    /// The refiner then filters nothing: image noise and texture above
    /// [`DetectorConfig::threshold`] stay, and nothing in the output marks
    /// them. On a noisy image raise the threshold.
    KeepCenterOfMass,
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

impl DetectorConfig {
    /// Search at half resolution: the fastest level on large images, for
    /// chessboard squares of 14 px and more, ChArUco squares of 80 px and more.
    ///
    /// Corners are found on a half-resolution copy of the image and refined at
    /// full resolution in a small window around each one, by the saddle-point
    /// refiner (radius 3).
    ///
    /// The gain is largest on images of several megapixels. On small images
    /// with many corners it can take longer than [`Self::balanced`]. An image
    /// whose shorter side is below 256 px is searched at full resolution.
    ///
    /// [Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need)
    /// gives the accuracy and false corners of each level.
    ///
    /// ```
    /// use chess_corners::{Detector, DetectorConfig};
    ///
    /// let detector = Detector::new(DetectorConfig::fast())?;
    /// # Ok::<(), chess_corners::ChessError>(())
    /// ```
    pub fn fast() -> Self {
        Self::balanced().with_scale(SearchScale::Half)
    }

    /// Search at full resolution: the default level, for chessboard squares of
    /// 7 px and more, PuzzleBoard squares of 20 px and more, ChArUco squares of
    /// 40 px and more.
    ///
    /// Corners are found on the image as it is and refined by the saddle-point
    /// refiner (radius 3). Their axes are fitted by
    /// [`OrientationMethod::RingFit`], as at every level.
    ///
    /// The [`threshold`](Self::threshold) of `60` keeps out about half of the
    /// false corners that `30` gives on texture and on the edges of a board. On
    /// dim or blurred images it also costs the faintest corners;
    /// `.with_threshold(30.0)` brings them back.
    ///
    /// [Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need)
    /// compares it with [`Self::fast`] and [`Self::thorough`].
    pub fn balanced() -> Self {
        Self {
            threshold: 60.0,
            scale: SearchScale::Full,
            refiner: Some(SaddlePoint::new(3).into()),
            orientation: Some(OrientationMethod::RingFit),
        }
    }

    /// Search at double resolution: the slowest level, for chessboard squares
    /// of 5 px and more, ChArUco squares of 20 px and more.
    ///
    /// Corners are found on a copy of the image enlarged 2 times and refined on
    /// the image itself by the saddle-point refiner (radius 2, so that its
    /// patch stays inside small squares). A corner the refiner rejects keeps
    /// its center-of-mass position ([`OnReject::KeepCenterOfMass`]).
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
    /// [Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need).
    pub fn thorough() -> Self {
        Self::balanced()
            .with_threshold(30.0)
            .with_scale(SearchScale::Double)
            .with_refiner(SaddlePoint::new(2).with_on_reject(OnReject::KeepCenterOfMass))
    }

    /// Replace the acceptance [`threshold`](Self::threshold).
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Replace the search [`scale`](Self::scale).
    pub fn with_scale(mut self, scale: SearchScale) -> Self {
        self.scale = scale;
        self
    }

    /// Place the corners with `refiner`, for example a [`SaddlePoint`]. See
    /// [`DetectorConfig::refiner`].
    pub fn with_refiner(mut self, refiner: impl Into<ImageRefiner>) -> Self {
        self.refiner = Some(refiner.into());
        self
    }

    /// Keep every corner at the center of mass of the detector's response.
    pub fn without_refiner(mut self) -> Self {
        self.refiner = None;
        self
    }

    /// Fit the axes of each corner with `method`. See
    /// [`DetectorConfig::orientation`].
    pub fn with_orientation(mut self, method: OrientationMethod) -> Self {
        self.orientation = Some(method);
        self
    }

    /// Skip the fit of the axes: every descriptor carries `axes: None`.
    pub fn without_orientation(mut self) -> Self {
        self.orientation = None;
        self
    }

    /// Check that the detector can run this config.
    ///
    /// [`Detector::new`](crate::Detector::new) and
    /// [`Detector::set_config`](crate::Detector::set_config) call it; call it
    /// yourself to check a config, for example one read from JSON, before
    /// building a detector. Fields, builders and deserialization accept any
    /// value of the right type.
    ///
    /// ```
    /// use chess_corners::{ChessError, DetectorConfig};
    ///
    /// let cfg = DetectorConfig::balanced().with_threshold(-1.0);
    /// assert!(matches!(cfg.validate(), Err(ChessError::InvalidThreshold(_))));
    /// ```
    ///
    /// # Errors
    ///
    /// - [`ChessError::InvalidThreshold`] when [`Self::threshold`] is
    ///   negative or not finite.
    /// - [`ChessError::InvalidSaddlePointRadius`] when
    ///   [`SaddlePoint::radius`] is outside `1..=255`.
    pub fn validate(&self) -> Result<(), ChessError> {
        if !(self.threshold.is_finite() && self.threshold >= 0.0) {
            return Err(ChessError::InvalidThreshold(self.threshold));
        }
        match self.refiner {
            Some(ImageRefiner::SaddlePoint(SaddlePoint { radius, .. }))
                if !(1..=MAX_SADDLE_POINT_RADIUS).contains(&radius) =>
            {
                Err(ChessError::InvalidSaddlePointRadius(radius))
            }
            _ => Ok(()),
        }
    }
}
