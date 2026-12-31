//! Why corners are missing, or why there are too many.
//!
//! [`Detector::diagnostics`] gives access to two things, both for the
//! detector's own config and one image:
//!
//! - [`DetectionReport`]: how many corner candidates there were, how many each
//!   stage dropped, and how the strongest response compares with the threshold.
//! - [`SearchedResponse`]: the response map the candidates come from.
//!
//! ```
//! use chess_corners::{Detector, DetectorConfig};
//!
//! let blank = vec![128u8; 128 * 128];
//! let detector = Detector::new(DetectorConfig::balanced())?;
//! let report = detector.diagnostics().report_u8(&blank, 128, 128)?;
//! assert_eq!(report.corners, 0);
//! // Nothing in this image looks like a corner:
//! assert!(report.search.strongest_response < report.search.threshold);
//! println!("{report}");
//! # Ok::<(), chess_corners::ChessError>(())
//! ```
//!
//! # Stability
//!
//! These types follow semver, but the numbers in them do not: a new release may
//! count, search or score differently even when it returns the same corners. Use
//! them to investigate, not as input of a program.

// It counts what the deprecated Radon detector drops, and keeps its old response maps.
#![allow(deprecated)]

use std::fmt;

use chess_corners_core::{Corner, PeakRejects};

/// Storage for a dense detector response map (one score per pixel).
pub use chess_corners_core::ResponseMap;

/// Compute the dense ChESS response of an image with explicit parameters. For
/// the map a [`Detector`] searches, use [`DetectorDiagnostics::response_map_u8`].
pub use chess_corners_core::chess_response_u8;

// Re-exporting a deprecated item counts as using it.
#[cfg(feature = "image")]
pub use crate::radon::radon_heatmap_image;
pub use crate::radon::radon_heatmap_u8;

use crate::error::{image_dims, ChessError};
use crate::multiscale::ResponseFrame;
use crate::Detector;

/// What one detection did, stage by stage. Print it with `{}`.
///
/// Every candidate is accounted for. In each [`SearchReport`],
///
/// ```text
/// found = candidates - removed_isolated - removed_not_saddle
///         - removed_by_refiner - removed_below_frame_threshold
/// ```
///
/// and [`corners`](Self::corners) is the `found` of the last search less
/// [`merged_duplicates`](Self::merged_duplicates).
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct DetectionReport {
    /// The search of the whole image. With a pyramid it runs on the smallest
    /// level, and what it finds only says where
    /// [`window_search`](Self::window_search) looks.
    pub search: SearchReport,
    /// The search at full resolution, in a window around each corner that
    /// [`search`](Self::search) found. `None` without a pyramid, when the
    /// image is too small for one, and when `search` found nothing.
    /// Neighbouring windows overlap, so it may count a corner more than once.
    pub window_search: Option<SearchReport>,
    /// Corners dropped because a stronger one lies within
    /// [`merge_radius`](crate::DetectorConfig::merge_radius).
    pub merged_duplicates: usize,
    /// Corners the detector returns.
    pub corners: usize,
}

/// One search for corners in a response map: how strong the response is, and
/// what became of the candidates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct SearchReport {
    /// Width of the searched response map, in pixels.
    pub width: usize,
    /// Height of the searched response map, in pixels.
    pub height: usize,
    /// Pixels of the searched map per input pixel: below 1 with a pyramid,
    /// above 1 with [`upscale`](crate::DetectorConfig::upscale) and with
    /// Radon's [`image_upsample`](crate::RadonConfig::image_upsample).
    pub scale: f32,
    /// The strongest response anywhere in the map. When it is above the
    /// threshold without any candidate, it lies too close to the image border.
    pub strongest_response: f32,
    /// The response a candidate must exceed. ChESS uses
    /// [`threshold`](crate::DetectorConfig::threshold) as it is; Radon
    /// multiplies it by the strongest response. In the windows of a pyramid,
    /// Radon candidates pass the threshold of their own window; this one, taken
    /// from the strongest corner, is then applied to what is left.
    pub threshold: f32,
    /// Local maxima of the response above the threshold (with Radon in the
    /// windows of a pyramid: above that of their window).
    pub candidates: usize,
    /// Candidates dropped because fewer than
    /// [`min_cluster_size`](crate::DetectionParams::min_cluster_size)
    /// neighbours have a positive response.
    pub removed_isolated: usize,
    /// Radon candidates dropped because the image around them is an edge and
    /// not a corner. Always 0 for ChESS.
    #[deprecated(since = "2.4.0", note = "only the deprecated Radon detector counts it")]
    pub removed_not_saddle: usize,
    /// ChESS candidates dropped because the refiner found no corner there.
    /// Always 0 for Radon. `thorough()` keeps them at their center of mass
    /// instead; see [`at_fallback_position`](Self::at_fallback_position).
    pub removed_by_refiner: usize,
    /// Radon corners dropped because they passed the threshold of their window
    /// but not that of the whole image. Always 0 for ChESS and without a
    /// pyramid.
    #[deprecated(since = "2.4.0", note = "only the deprecated Radon detector counts it")]
    pub removed_below_frame_threshold: usize,
    /// Candidates that are left.
    pub found: usize,
    /// How many of [`found`](Self::found) the image refiner did not place,
    /// because it rejected them or did not converge. They keep a less accurate
    /// position: the ChESS center of mass
    /// ([`OnRefinerReject::KeepCenterOfMass`](crate::OnRefinerReject)), the
    /// Radon peak fit, or the refiner's first fit.
    pub at_fallback_position: usize,
}

impl SearchReport {
    /// A search that kept `peaks` candidates and dropped `rejects`.
    pub(crate) fn of_peaks(threshold: f32, peaks: usize, rejects: PeakRejects) -> Self {
        Self {
            strongest_response: rejects.strongest_response,
            threshold,
            candidates: peaks + rejects.isolated + rejects.not_saddle,
            removed_isolated: rejects.isolated,
            removed_not_saddle: rejects.not_saddle,
            ..Self::default()
        }
    }

    /// The search of this window and that of another one.
    pub(crate) fn plus(self, other: Self) -> Self {
        Self {
            strongest_response: self.strongest_response.max(other.strongest_response),
            candidates: self.candidates + other.candidates,
            removed_isolated: self.removed_isolated + other.removed_isolated,
            removed_not_saddle: self.removed_not_saddle + other.removed_not_saddle,
            ..self
        }
    }

    /// The search ran on a response map with this `frame`.
    pub(crate) fn on_image(self, frame: &ResponseFrame) -> Self {
        let [width, height] = frame.size;
        Self {
            width,
            height,
            scale: frame.scale,
            ..self
        }
    }

    /// The refiner left `corners` of the peaks.
    pub(crate) fn finding(self, corners: &[Corner]) -> Self {
        let peaks = self.candidates - self.removed_isolated - self.removed_not_saddle;
        Self {
            removed_by_refiner: peaks - corners.len(),
            ..self.leaving(corners)
        }
    }

    /// The `threshold` of the whole image left `corners` of those found.
    pub(crate) fn accepting(self, threshold: f32, corners: &[Corner]) -> Self {
        Self {
            threshold,
            removed_below_frame_threshold: self.found - corners.len(),
            ..self.leaving(corners)
        }
    }

    fn leaving(self, corners: &[Corner]) -> Self {
        Self {
            found: corners.len(),
            at_fallback_position: corners.iter().filter(|c| c.at_fallback_position()).count(),
            ..self
        }
    }
}

/// One line of a report: a label and a right-aligned value.
fn line(f: &mut fmt::Formatter<'_>, label: &str, value: impl fmt::Display) -> fmt::Result {
    // As a string, because not every `Display` pads itself.
    writeln!(f, "{label:<30}{:>10}", value.to_string())
}

impl fmt::Display for SearchReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (width, height, scale) = (self.width, self.height, self.scale);
        line(f, "  pixels", format_args!("{width}x{height}"))?;
        line(f, "  pixels per input pixel", scale)?;
        line(
            f,
            "  strongest response",
            format_args!("{:.1}", self.strongest_response),
        )?;
        line(f, "  threshold", format_args!("{:.1}", self.threshold))?;
        line(f, "  candidates", self.candidates)?;
        line(f, "  - isolated", self.removed_isolated)?;
        // Stages of one detector only: silent unless they did something.
        if self.removed_not_saddle > 0 {
            line(f, "  - edge, not corner", self.removed_not_saddle)?;
        }
        line(f, "  - rejected by the refiner", self.removed_by_refiner)?;
        if self.removed_below_frame_threshold > 0 {
            let removed = self.removed_below_frame_threshold;
            line(f, "  - weak for the whole image", removed)?;
        }
        line(f, "  = found", self.found)?;
        line(f, "    at a fallback position", self.at_fallback_position)
    }
}

impl fmt::Display for DetectionReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "search of the whole image\n{}", self.search)?;
        if let Some(windows) = &self.window_search {
            write!(f, "search around each of them\n{windows}")?;
        }
        line(f, "merged duplicates", self.merged_duplicates)?;
        write!(f, "{:<30}{:>10}", "corners", self.corners)
    }
}

/// The response map a detector searches as a whole, and where its pixels lie
/// on the input image.
///
/// With a pyramid it is the response of the smallest level, with
/// [`upscale`](crate::DetectorConfig::upscale) that of the enlarged image.
/// [`DetectionReport::search`] describes the search of this map.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SearchedResponse {
    /// The response, one value per pixel of the map.
    pub map: ResponseMap,
    /// Pixels of the map per input pixel.
    pub scale: f32,
    /// Input coordinate, in x and in y, of the map's pixel 0. It is not 0 when
    /// the image was resampled, because the pixels of the two images are then
    /// centred on different points.
    pub origin: f32,
}

impl SearchedResponse {
    pub(crate) fn new(map: ResponseMap, frame: &ResponseFrame) -> Self {
        debug_assert_eq!([map.width(), map.height()], frame.size);
        Self {
            map,
            scale: frame.scale,
            origin: frame.origin,
        }
    }

    /// The input position of the map position `xy`:
    /// `origin + xy / scale`.
    pub fn to_input(&self, xy: [f32; 2]) -> [f32; 2] {
        xy.map(|v| self.origin + v / self.scale)
    }
}

/// The diagnostics of one [`Detector`]; see [`Detector::diagnostics`].
///
/// Each call works on buffers of its own and leaves the detector as it is.
pub struct DetectorDiagnostics<'a> {
    detector: &'a Detector,
}

impl<'a> DetectorDiagnostics<'a> {
    /// Wrap a borrowed detector. Constructed via [`Detector::diagnostics`].
    pub(crate) fn new(detector: &'a Detector) -> Self {
        Self { detector }
    }

    /// Detect corners in an 8-bit grayscale buffer of `width * height` bytes,
    /// row by row, and report what each stage did. The detection is that of
    /// [`Detector::detect_u8`].
    ///
    /// # Errors
    ///
    /// Returns [`ChessError::DimensionMismatch`] if
    /// `img.len() != width * height`.
    pub fn report_u8(
        &self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<DetectionReport, ChessError> {
        self.detector.report_u8(img, width, height)
    }

    /// [`Self::report_u8`] for an [`image::GrayImage`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::report_u8`].
    #[cfg(feature = "image")]
    pub fn report(&self, img: &image::GrayImage) -> Result<DetectionReport, ChessError> {
        self.report_u8(img.as_raw(), img.width(), img.height())
    }

    /// The response map the detector searches in an 8-bit grayscale buffer of
    /// `width * height` bytes, row by row: ChESS or Radon, at the resolution
    /// the config searches.
    ///
    /// # Errors
    ///
    /// Returns [`ChessError::DimensionMismatch`] if
    /// `img.len() != width * height`.
    pub fn response_map_u8(
        &self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<SearchedResponse, ChessError> {
        self.detector.response_map_u8(img, width, height)
    }

    /// [`Self::response_map_u8`] for an [`image::GrayImage`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::response_map_u8`].
    #[cfg(feature = "image")]
    pub fn response_map(&self, img: &image::GrayImage) -> Result<SearchedResponse, ChessError> {
        self.response_map_u8(img.as_raw(), img.width(), img.height())
    }

    /// The ChESS response at input resolution, whatever the strategy, pyramid
    /// and upscaling of the config.
    ///
    /// # Errors
    ///
    /// Returns [`ChessError::DimensionMismatch`] if
    /// `img.len() != width * height`.
    #[deprecated(
        since = "2.3.0",
        note = "use `response_map_u8`: with a pyramid or upscaling the detector does not search \
                this map"
    )]
    pub fn chess_response_u8(
        &self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<ResponseMap, ChessError> {
        let (w, h) = image_dims(img, width, height)?;
        let params = self.detector.config().chess_params();
        Ok(chess_response_u8(img, w, h, &params))
    }

    /// The Radon response of the input, upscaled if the config says so,
    /// whatever its strategy and pyramid.
    ///
    /// # Errors
    ///
    /// Returns [`ChessError::DimensionMismatch`] if
    /// `img.len() != width * height`. Returns [`ChessError::Upscale`]
    /// if the detector's upscale configuration is invalid.
    #[deprecated(
        since = "2.3.0",
        note = "use `response_map_u8`: it follows the pyramid and returns the scale"
    )]
    pub fn radon_heatmap_u8(
        &self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<ResponseMap, ChessError> {
        crate::radon::radon_heatmap_u8(img, width, height, self.detector.config())
    }

    /// [`Self::radon_heatmap_u8`] for an [`image::GrayImage`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::radon_heatmap_u8`].
    #[cfg(feature = "image")]
    #[deprecated(
        since = "2.3.0",
        note = "use `response_map`: it follows the pyramid and returns the scale"
    )]
    pub fn radon_heatmap(&self, img: &image::GrayImage) -> Result<ResponseMap, ChessError> {
        self.radon_heatmap_u8(img.as_raw(), img.width(), img.height())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Detector, DetectorConfig};
    use chess_corners_testutil::aa_chessboard;

    fn synthetic_board(size: usize) -> Vec<u8> {
        aa_chessboard(size, 12, (0.0, 0.0), 20, 220)
    }

    #[test]
    fn chess_response_map_is_plausibly_shaped_for_chess_strategy() {
        let size = 96usize;
        let img = synthetic_board(size);
        let det = Detector::new(DetectorConfig::chess()).unwrap();

        let map = det
            .diagnostics()
            .chess_response_u8(&img, size as u32, size as u32)
            .unwrap();

        assert_eq!(map.width(), size);
        assert_eq!(map.height(), size);
        assert_eq!(map.data().len(), size * size);
        let max = map.data().iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max > 0.0,
            "expected a positive ChESS response somewhere on a synthetic board"
        );
    }

    #[test]
    fn radon_heatmap_is_plausibly_shaped_for_radon_strategy() {
        let size = 96usize;
        let img = synthetic_board(size);
        let det = Detector::new(DetectorConfig::radon()).unwrap();

        let map = det
            .diagnostics()
            .radon_heatmap_u8(&img, size as u32, size as u32)
            .unwrap();

        assert!(map.width() > 0 && map.height() > 0);
        assert_eq!(map.data().len(), map.width() * map.height());
        let max = map.data().iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max > 0.0,
            "expected a positive Radon response somewhere on a synthetic board"
        );
    }

    #[test]
    fn chess_response_u8_reports_dimension_mismatch() {
        let det = Detector::with_default();
        let img = vec![0u8; 10];
        let err = det.diagnostics().chess_response_u8(&img, 8, 8).unwrap_err();
        match err {
            ChessError::DimensionMismatch { expected, actual } => {
                assert_eq!(expected, 64);
                assert_eq!(actual, 10);
            }
            other => panic!("expected ChessError::DimensionMismatch, got {other:?}"),
        }
    }
}
