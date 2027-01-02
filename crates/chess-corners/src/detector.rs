//! High-level chessboard-corner detector with reusable scratch buffers.
//!
//! [`Detector`] is the primary entry point for the `chess-corners`
//! crate. It owns the [`DetectorConfig`] and the scratch buffers
//! (pyramid, upscale, …) required to run detection without
//! re-allocating across frames.
//!
//! ```
//! use chess_corners::{Detector, DetectorConfig};
//!
//! // 8×8 black/white checkerboard of 16-pixel squares (128×128).
//! let mut img = vec![0u8; 128 * 128];
//! for y in 0..128 {
//!     for x in 0..128 {
//!         if ((x / 16) + (y / 16)) % 2 == 0 {
//!             img[y * 128 + x] = 255;
//!         }
//!     }
//! }
//!
//! let mut detector = Detector::new(DetectorConfig::default())?;
//! let corners = detector.detect_u8(&img, 128, 128)?;
//! assert!(!corners.is_empty());
//! # Ok::<(), chess_corners::ChessError>(())
//! ```

use box_image_pyramid::PyramidBuffers;
use chess_corners_core::ImageView;

use crate::diagnostics::{DetectionReport, SearchedResponse};
use crate::error::image_dims;
use crate::multiscale::{self, has_half_level, FrameImages, ResponseBuffers};
use crate::roi::RoiCrop;
use crate::upscale::upscale_bilinear;
use crate::{ChessError, CornerDescriptor, DetectorConfig, Roi, SearchScale};

/// High-level chessboard-corner detector.
///
/// Owns the pyramid, response and upscaling scratch buffers so the
/// caller can reuse them across successive frames.
pub struct Detector {
    cfg: DetectorConfig,
    pyramid: PyramidBuffers,
    responses: ResponseBuffers,
    /// The enlarged copy of the input, when the config searches one.
    upscaled: Vec<u8>,
    /// The crop an ROI detection runs on.
    roi_pixels: Vec<u8>,
}

impl Detector {
    /// Build a detector with the given config.
    ///
    /// # Errors
    ///
    /// Returns the error of [`DetectorConfig::validate`] when the config is
    /// invalid.
    pub fn new(cfg: DetectorConfig) -> Result<Self, ChessError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            pyramid: PyramidBuffers::default(),
            responses: ResponseBuffers::default(),
            upscaled: Vec::new(),
            roi_pixels: Vec::new(),
        })
    }

    /// Build a detector with the default config.
    pub fn with_default() -> Self {
        // `DetectorConfig::default()` passes `validate`, so `new` cannot
        // fail here.
        Self::new(DetectorConfig::default()).expect("default DetectorConfig is always valid")
    }

    /// Borrow the active config.
    pub fn config(&self) -> &DetectorConfig {
        &self.cfg
    }

    /// Replace the active config.
    ///
    /// # Errors
    ///
    /// Returns the error of [`DetectorConfig::validate`] when the new config
    /// is invalid; the detector then keeps its current one.
    pub fn set_config(&mut self, cfg: DetectorConfig) -> Result<(), ChessError> {
        cfg.validate()?;
        self.cfg = cfg;
        Ok(())
    }

    /// Detect chessboard corners from a raw 8-bit grayscale buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ChessError::DimensionMismatch`] if `img.len() !=
    /// width * height`, and [`ChessError::ImageTooLarge`] if the search needs
    /// more memory than the platform can address.
    pub fn detect_u8(
        &mut self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<CornerDescriptor>, ChessError> {
        self.detect_frame_u8(img, width, height, None, None)
    }

    /// Run the whole pipeline on `img`, counting what each stage
    /// dropped in `report`. With `roi`, `img` is its crop and only the corners
    /// inside the ROI are returned, in the coordinates of the crop.
    fn detect_frame_u8(
        &mut self,
        img: &[u8],
        width: u32,
        height: u32,
        roi: Option<&RoiCrop>,
        report: Option<&mut DetectionReport>,
    ) -> Result<Vec<CornerDescriptor>, ChessError> {
        // Split-borrow: `images` may borrow `self.upscaled` while the
        // detection call borrows the other fields.
        let images = frame_images(&self.cfg, &mut self.upscaled, img, width, height)?;
        Ok(multiscale::detect_with_buffers(
            images.with_roi(roi),
            &self.cfg,
            &mut self.pyramid,
            &mut self.responses,
            report,
        ))
    }

    /// Detect chessboard corners from an [`image::GrayImage`].
    ///
    /// # Errors
    ///
    /// Returns [`ChessError::ImageTooLarge`] as [`Detector::detect_u8`] does.
    #[cfg(feature = "image")]
    pub fn detect(&mut self, img: &image::GrayImage) -> Result<Vec<CornerDescriptor>, ChessError> {
        self.detect_u8(img.as_raw(), img.width(), img.height())
    }

    /// Detect chessboard corners inside the rectangle `roi` of a raw 8-bit
    /// grayscale image, without searching the rest of it.
    ///
    /// Returns the corners with `x0 <= x < x1` and `y0 <= y < y1` that
    /// [`Detector::detect_u8`] returns for the whole image, in the same
    /// full-image coordinates and up to floating-point rounding. Where corners
    /// lie within a few pixels of each other, which of them
    /// [merge](crate::diagnostics::DetectionReport::merged_duplicates) can
    /// depend on corners outside the ROI, so some can differ.
    ///
    /// Where there is no real corner, as in noise, rounding decides the axes.
    ///
    /// The part of `roi` outside the image is ignored. When nothing is left,
    /// the result is empty.
    ///
    /// # Errors
    ///
    /// Same as [`Detector::detect_u8`].
    pub fn detect_u8_roi(
        &mut self,
        img: &[u8],
        width: u32,
        height: u32,
        roi: Roi,
    ) -> Result<Vec<CornerDescriptor>, ChessError> {
        let (src_w, src_h) = image_dims(img, width, height)?;
        let Some(roi) = RoiCrop::new(roi, [src_w, src_h], &self.cfg) else {
            return Ok(Vec::new());
        };

        let [xs, ys] = &roi.crop;
        let mut pixels = std::mem::take(&mut self.roi_pixels);
        pixels.clear();
        for row in img[ys.start * src_w..ys.end * src_w].chunks_exact(src_w) {
            pixels.extend_from_slice(&row[xs.clone()]);
        }
        let found =
            self.detect_frame_u8(&pixels, xs.len() as u32, ys.len() as u32, Some(&roi), None);
        self.roi_pixels = pixels;

        let mut corners = found?;
        for c in &mut corners {
            [c.x, c.y] = roi.to_image([c.x, c.y]);
        }
        Ok(corners)
    }

    /// Detect chessboard corners inside a rectangular region `roi` of an
    /// [`image::GrayImage`].
    ///
    /// See [`Detector::detect_u8_roi`] for which corners it returns.
    ///
    /// # Errors
    ///
    /// Same as [`Detector::detect_u8_roi`].
    #[cfg(feature = "image")]
    pub fn detect_roi(
        &mut self,
        img: &image::GrayImage,
        roi: Roi,
    ) -> Result<Vec<CornerDescriptor>, ChessError> {
        self.detect_u8_roi(img.as_raw(), img.width(), img.height(), roi)
    }

    /// What the detector does with an image: a count per stage, and the
    /// response map it searches.
    ///
    /// This is the opt-in channel for finding out why corners are missing or
    /// why there are too many. It carries a looser stability promise than
    /// [`Detector::detect`]; see [`crate::diagnostics`].
    pub fn diagnostics(&self) -> crate::diagnostics::DetectorDiagnostics<'_> {
        crate::diagnostics::DetectorDiagnostics::new(self)
    }

    /// Detect with buffers of its own and report the stages; see
    /// [`DetectorDiagnostics::report_u8`](crate::diagnostics::DetectorDiagnostics::report_u8).
    pub(crate) fn report_u8(
        &self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<DetectionReport, ChessError> {
        let mut report = DetectionReport::default();
        let mut detector = Self::new(self.cfg)?;
        detector.detect_frame_u8(img, width, height, None, Some(&mut report))?;
        Ok(report)
    }

    /// See
    /// [`DetectorDiagnostics::response_map_u8`](crate::diagnostics::DetectorDiagnostics::response_map_u8).
    pub(crate) fn response_map_u8(
        &self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<SearchedResponse, ChessError> {
        let mut upscaled = Vec::new();
        let images = frame_images(&self.cfg, &mut upscaled, img, width, height)?;
        Ok(multiscale::searched_response(images, &self.cfg))
    }
}

/// The images `cfg` detects on: `img`, and its enlarged copy in `upscaled`
/// when `cfg` searches one.
fn frame_images<'a>(
    cfg: &DetectorConfig,
    upscaled: &'a mut Vec<u8>,
    img: &'a [u8],
    width: u32,
    height: u32,
) -> Result<FrameImages<'a>, ChessError> {
    let (w, h) = image_dims(img, width, height)?;
    check_addressable(cfg, w, h)?;
    let input = ImageView::new(w, h, img).expect("dimensions were checked above");
    let factor = cfg.scale.upscale();
    if factor == 1 {
        return Ok(FrameImages::unscaled(input));
    }
    let detection = upscale_bilinear(input, factor, upscaled);
    Ok(FrameImages::upscaled(input, detection, factor))
}

/// [`ChessError::ImageTooLarge`] unless the target can address the input, the
/// copy of it that `cfg` searches, and the response of the searched pixels. An
/// allocation beyond that would abort the program.
fn check_addressable(cfg: &DetectorConfig, w: usize, h: usize) -> Result<(), ChessError> {
    let upscale = cfg.scale.upscale();
    let input = w as u128 * h as u128;
    let searched = if has_half_level(cfg.scale, [w, h]) {
        input / 4
    } else {
        input * u128::from(upscale).pow(2)
    };
    let copy = if cfg.scale == SearchScale::Full {
        0
    } else {
        searched
    };
    let response = searched * size_of::<f32>() as u128;
    // No allocation exceeds `isize::MAX` bytes, and the response is the largest.
    if response <= isize::MAX as u128 && input + copy + response <= usize::MAX as u128 {
        return Ok(());
    }
    Err(ChessError::ImageTooLarge {
        width: w,
        height: h,
        upscale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SaddlePoint, SearchScale};
    use chess_corners_testutil::aa_chessboard;

    fn synthetic_board(size: usize) -> Vec<u8> {
        aa_chessboard(size, 12, (0.0, 0.0), 20, 220)
    }

    fn roi(x0: usize, y0: usize, x1: usize, y1: usize) -> Roi {
        Roi::new(x0, y0, x1, y1).expect("valid roi")
    }

    #[test]
    fn detect_u8_reports_dimension_mismatch() {
        let mut det = Detector::with_default();
        let img = vec![0u8; 10];
        let err = det.detect_u8(&img, 8, 8).unwrap_err();
        match err {
            ChessError::DimensionMismatch { expected, actual } => {
                assert_eq!(expected, 64);
                assert_eq!(actual, 10);
            }
            other => panic!("expected ChessError::DimensionMismatch, got {other:?}"),
        }
    }

    #[test]
    fn set_config_valid_swap_changes_detection_outcome() {
        let size = 96usize;
        let img = synthetic_board(size);

        let mut det = Detector::new(DetectorConfig::default().with_threshold(30.0)).unwrap();
        let low_threshold = det.detect_u8(&img, size as u32, size as u32).unwrap();
        assert!(
            !low_threshold.is_empty(),
            "expected corners at a low threshold"
        );

        det.set_config(DetectorConfig::default().with_threshold(5000.0))
            .expect("valid config");
        let high_threshold = det.detect_u8(&img, size as u32, size as u32).unwrap();
        assert!(
            high_threshold.len() < low_threshold.len(),
            "raising the response threshold far above real corner strengths \
             must suppress detections: low={} high={}",
            low_threshold.len(),
            high_threshold.len()
        );
    }

    #[test]
    fn set_config_rejects_an_invalid_config_and_leaves_detector_usable() {
        let original = DetectorConfig::default().with_scale(SearchScale::Double);
        let mut det = Detector::new(original).unwrap();
        let bad = DetectorConfig::default().with_refiner(SaddlePoint::new(0));
        let err = det.set_config(bad).unwrap_err();
        assert!(matches!(err, ChessError::InvalidSaddlePointRadius(0)));
        assert_eq!(*det.config(), original);
        let corners = det.detect_u8(&synthetic_board(64), 64, 64).unwrap();
        assert!(!corners.is_empty());
    }

    #[test]
    fn detect_u8_roi_reports_dimension_mismatch() {
        let mut det = Detector::with_default();
        let img = vec![0u8; 10];
        let err = det.detect_u8_roi(&img, 8, 8, roi(0, 0, 4, 4)).unwrap_err();
        assert!(matches!(err, ChessError::DimensionMismatch { .. }));
    }
}
