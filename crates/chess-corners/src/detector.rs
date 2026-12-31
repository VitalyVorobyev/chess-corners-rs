//! High-level chessboard-corner detector with reusable scratch buffers.
//!
//! [`Detector`] is the primary entry point for the `chess-corners`
//! crate. It owns the [`DetectorConfig`] and the scratch buffers
//! (pyramid, upscale, …) required to run detection without
//! re-allocating across frames. It dispatches to either the ChESS or
//! the Radon strategy depending on the active [`DetectorConfig::strategy`].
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

// It runs the deprecated Radon detector too.
#![allow(deprecated)]

use box_image_pyramid::PyramidBuffers;
use chess_corners_core::{ChessBuffers, RadonBuffers};

use crate::diagnostics::{DetectionReport, SearchedResponse};
use crate::error::image_dims;
use crate::multiscale::{self, Frame, FrameImages};
use crate::roi::RoiCrop;
use crate::upscale::{self, UpscaledImage};
use crate::{ChessError, CornerDescriptor, DetectorConfig, Roi};
use chess_corners_core::ImageView;

/// High-level chessboard-corner detector.
///
/// Owns the pyramid and detector-specific scratch buffers so the
/// caller can reuse them across successive frames.
pub struct Detector {
    cfg: DetectorConfig,
    pyramid: PyramidBuffers,
    chess_buffers: ChessBuffers,
    radon_buffers: RadonBuffers,
    upscale: UpscaledImage,
    /// The crop an ROI detection runs on.
    roi_pixels: Vec<u8>,
    /// Noise σ of the most recent detection; see [`Detector::last_noise_sigma`].
    last_noise_sigma: Option<f32>,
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
            chess_buffers: ChessBuffers::default(),
            radon_buffers: RadonBuffers::default(),
            upscale: UpscaledImage::default(),
            roi_pixels: Vec::new(),
            last_noise_sigma: None,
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
    /// width * height`. Returns [`ChessError::Upscale`] if the upscale
    /// configuration becomes invalid (this should not normally
    /// happen — [`Detector::new`] / [`Detector::set_config`] validate
    /// up-front).
    pub fn detect_u8(
        &mut self,
        img: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<CornerDescriptor>, ChessError> {
        self.last_noise_sigma = None;
        let cfg = self.cfg;
        let frame = self.detect_frame_u8(img, width, height, &cfg, None, None)?;
        self.last_noise_sigma = frame.noise_sigma;
        Ok(frame.corners)
    }

    /// Run the whole pipeline of `cfg` on `img`, counting what each stage
    /// dropped in `report`. With `roi`, `img` is its crop and only the corners
    /// inside the ROI are returned, in the coordinates of the crop.
    fn detect_frame_u8(
        &mut self,
        img: &[u8],
        width: u32,
        height: u32,
        cfg: &DetectorConfig,
        roi: Option<&RoiCrop>,
        report: Option<&mut DetectionReport>,
    ) -> Result<Frame, ChessError> {
        // Split-borrow: `images` may borrow `self.upscale` while the
        // detection call borrows the other fields.
        let images = frame_images(cfg, &mut self.upscale, img, width, height)?;
        Ok(multiscale::detect_with_buffers(
            images.with_roi(roi),
            cfg,
            &mut self.pyramid,
            &mut self.chess_buffers,
            &mut self.radon_buffers,
            report,
        ))
    }

    /// Detect chessboard corners from an [`image::GrayImage`].
    ///
    /// # Errors
    ///
    /// Returns [`ChessError::Upscale`] if the upscale configuration
    /// becomes invalid.
    #[cfg(feature = "image")]
    pub fn detect(&mut self, img: &image::GrayImage) -> Result<Vec<CornerDescriptor>, ChessError> {
        self.detect_u8(img.as_raw(), img.width(), img.height())
    }

    /// Detect chessboard corners inside the rectangle `roi` of a raw 8-bit
    /// grayscale image, without searching the rest of it.
    ///
    /// Returns the corners with `x0 <= x < x1` and `y0 <= y < y1` that
    /// [`Detector::detect_u8`] returns for the whole image, in the same
    /// full-image coordinates and up to floating-point rounding. A few corners
    /// can differ with these settings:
    ///
    /// - **Radon**, whose threshold is a fraction of the strongest response in
    ///   the searched pixels: an ROI can add weaker corners, and rarely lose
    ///   one close to the threshold (up to 0.3% with `upscale`, on noisy
    ///   synthetic boards).
    /// - A **`merge_radius`** near or above the corner spacing: which corners
    ///   merge then depends on corners outside the ROI.
    /// - **`upscale` with a pyramid** and a ChESS `threshold` of 20 or less:
    ///   fewer than 1 corner in 3,000.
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
        self.last_noise_sigma = None;
        let (src_w, src_h) = image_dims(img, width, height)?;
        let Some(roi) = RoiCrop::new(roi, img, [src_w, src_h], &self.cfg) else {
            return Ok(Vec::new());
        };

        let [xs, ys] = &roi.crop;
        let mut pixels = std::mem::take(&mut self.roi_pixels);
        pixels.clear();
        for row in img[ys.start * src_w..ys.end * src_w].chunks_exact(src_w) {
            pixels.extend_from_slice(&row[xs.clone()]);
        }
        let frame = self.detect_frame_u8(
            &pixels,
            xs.len() as u32,
            ys.len() as u32,
            &roi.cfg,
            Some(&roi),
            None,
        );
        self.roi_pixels = pixels;

        let mut frame = frame?;
        for c in &mut frame.corners {
            [c.x, c.y] = roi.to_image([c.x, c.y]);
        }
        self.last_noise_sigma = frame.noise_sigma;
        Ok(frame.corners)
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

    /// The image noise σ, in gray levels, that the position covariances of
    /// the most recent detection were computed with.
    ///
    /// It describes the frame the last [`detect_u8`](Self::detect_u8),
    /// [`detect`](Self::detect), [`detect_u8_roi`](Self::detect_u8_roi) or
    /// [`detect_roi`](Self::detect_roi) call returned: the known noise
    /// level ([`NoiseLevel::Known`](crate::NoiseLevel::Known)), or the
    /// per-image estimate (the value
    /// [`estimate_noise_sigma_u8`](crate::estimate_noise_sigma_u8) returns
    /// for the same image). Use it to audit the covariances or to re-scale
    /// their noise term with another σ.
    ///
    /// `None` when that frame has no position covariance: under
    /// [`Uncertainty::Off`](crate::Uncertainty::Off) (the default), when no
    /// corner's localizer reported one (on upscaled input only an image
    /// refiner does), or when the estimate declined. Also `None` before the first detection and after a
    /// detection that returned an error.
    #[deprecated(
        since = "2.3.0",
        note = "it serves only the deprecated position covariance; to weight corners, use one constant: the localization error of the saddle-point refiner is about 0.05 px per axis on real images"
    )]
    pub fn last_noise_sigma(&self) -> Option<f32> {
        self.last_noise_sigma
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
        detector.detect_frame_u8(img, width, height, &self.cfg, None, Some(&mut report))?;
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
        let mut upscaled = UpscaledImage::default();
        let images = frame_images(&self.cfg, &mut upscaled, img, width, height)?;
        Ok(multiscale::searched_response(images, &self.cfg))
    }
}

/// The images `cfg` detects on: `img`, and its copy in `upscaled` when `cfg`
/// upscales.
fn frame_images<'a>(
    cfg: &DetectorConfig,
    upscaled: &'a mut UpscaledImage,
    img: &'a [u8],
    width: u32,
    height: u32,
) -> Result<FrameImages<'a>, ChessError> {
    let (w, h) = image_dims(img, width, height)?;
    let input = ImageView::from_u8_slice(w, h, img).expect("dimensions were checked above");
    let factor = cfg.upscale.effective_factor();
    if factor <= 1 {
        return Ok(FrameImages::unscaled(input));
    }
    let detection = upscale::upscale_bilinear(img, w, h, factor, upscaled)?;
    Ok(FrameImages::upscaled(input, detection, factor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UpscaleConfig;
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

        let mut det = Detector::new(DetectorConfig::chess().with_threshold(30.0)).unwrap();
        let low_threshold = det.detect_u8(&img, size as u32, size as u32).unwrap();
        assert!(
            !low_threshold.is_empty(),
            "expected corners at the default threshold"
        );

        det.set_config(DetectorConfig::chess().with_threshold(5000.0))
            .expect("valid upscale config");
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
    fn set_config_rejects_invalid_upscale_and_leaves_detector_usable() {
        let mut det = Detector::new(DetectorConfig::chess()).unwrap();
        let original_upscale = det.config().upscale;

        let bad = DetectorConfig::chess().with_upscale(UpscaleConfig::fixed(5));
        let err = det.set_config(bad).unwrap_err();
        assert!(matches!(err, ChessError::Upscale(_)));

        // The failed swap must not have mutated the active config.
        assert_eq!(det.config().upscale, original_upscale);

        // The detector must still be usable after the rejected swap.
        let img = synthetic_board(64);
        let corners = det.detect_u8(&img, 64, 64).unwrap();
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
