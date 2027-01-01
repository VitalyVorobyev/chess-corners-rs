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

use std::fmt;

use chess_corners_core::{internal::at_fallback_position, Corner};

/// Storage for a dense detector response map (one score per pixel).
pub use chess_corners_core::ResponseMap;

/// Compute the dense ChESS response of an image at its own resolution. For the
/// map a [`Detector`] searches, use [`DetectorDiagnostics::response_map_u8`].
pub use chess_corners_core::chess_response_u8;

use crate::error::ChessError;
use crate::multiscale::ResponseFrame;
use crate::Detector;

/// What one detection did, stage by stage. Print it with `{}`.
///
/// Every candidate is accounted for. In each [`SearchReport`],
///
/// ```text
/// found = candidates - removed_isolated - removed_by_refiner
/// ```
///
/// and [`corners`](Self::corners) is the `found` of the last search less
/// [`merged_duplicates`](Self::merged_duplicates).
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct DetectionReport {
    /// The search of the whole image. With
    /// [`SearchScale::Half`](crate::SearchScale::Half) it runs on the
    /// half-resolution copy, and what it finds only says where
    /// [`window_search`](Self::window_search) looks.
    pub search: SearchReport,
    /// The search at full resolution, in a window around each corner that
    /// [`search`](Self::search) found. `None` at the other scales, when the
    /// image is too small for a half-resolution copy, and when `search` found
    /// nothing.
    /// Neighbouring windows overlap, so it may count a corner more than once.
    pub window_search: Option<SearchReport>,
    /// Corners dropped because a stronger one lies within 3 input pixels.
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
    /// Pixels of the searched map per input pixel; see
    /// [`DetectorConfig::scale`](crate::DetectorConfig::scale).
    pub scale: f32,
    /// The strongest response anywhere in the map. When it is above the
    /// threshold without any candidate, it lies too close to the image border.
    pub strongest_response: f32,
    /// The response a candidate must exceed: the config's
    /// [`threshold`](crate::DetectorConfig::threshold).
    pub threshold: f32,
    /// Local maxima of the response above the threshold.
    pub candidates: usize,
    /// Candidates dropped because fewer than two of the 24 pixels around them
    /// have a positive response.
    pub removed_isolated: usize,
    /// Candidates dropped because the refiner found no corner there.
    /// `thorough()` keeps them at their center of mass
    /// instead; see [`at_fallback_position`](Self::at_fallback_position).
    pub removed_by_refiner: usize,
    /// Candidates that are left.
    pub found: usize,
    /// How many of [`found`](Self::found) the image refiner did not place,
    /// because it rejected them or did not converge. They keep a less accurate
    /// position: the center of mass
    /// ([`OnReject::KeepCenterOfMass`](crate::OnReject::KeepCenterOfMass)) or the
    /// refiner's first fit.
    pub at_fallback_position: usize,
}

impl SearchReport {
    /// The search of this window and that of another one.
    pub(crate) fn plus(self, other: Self) -> Self {
        Self {
            strongest_response: self.strongest_response.max(other.strongest_response),
            candidates: self.candidates + other.candidates,
            removed_isolated: self.removed_isolated + other.removed_isolated,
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
        Self {
            removed_by_refiner: self.candidates - self.removed_isolated - corners.len(),
            found: corners.len(),
            at_fallback_position: corners.iter().filter(|c| at_fallback_position(c)).count(),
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
        line(f, "  - rejected by the refiner", self.removed_by_refiner)?;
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
/// It is the response of the half-resolution or the enlarged copy when
/// [`DetectorConfig::scale`](crate::DetectorConfig::scale) asks for one.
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
    /// `width * height` bytes, row by row, at the resolution the config
    /// searches.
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
}
