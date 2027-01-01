//! The crop that detection inside a region of interest runs on.
//!
//! [`crate::Detector::detect_u8_roi`] runs the whole pipeline on a crop and
//! keeps the corners inside the ROI. The crop extends past the ROI by the
//! farthest pixel any stage reads for such a corner, so that the pipeline sees
//! there what it sees in the whole image.

use core::ops::Range;

use chess_corners_core::internal::{
    CenterOfMassRefiner, CornerRefiner, MERGE_RADIUS, NMS_RADIUS, RING_RADIUS,
};
use chess_corners_core::{Roi, SaddlePointRefiner};

use crate::multiscale::{has_half_level, MIN_SEARCH, SEED_RADIUS};
use crate::{DetectorConfig, ImageRefiner};

/// Where detection inside an ROI runs and which corners it keeps, in pixels
/// of the image, as `[x, y]` ranges.
pub(crate) struct RoiCrop {
    /// The ROI clamped to the image.
    keep: [Range<usize>; 2],
    /// The pixels the pipeline runs on.
    pub(crate) crop: [Range<usize>; 2],
    /// Whether the whole image has a half-resolution level: the crop then has
    /// one too, although it may be too small for one of its own.
    pub(crate) half_level: bool,
}

impl RoiCrop {
    /// The crop for `roi` of an image of `size = [width, height]` that `cfg`
    /// detects on. `None` when `roi` has no pixel in the image.
    pub(crate) fn new(roi: Roi, size: [usize; 2], cfg: &DetectorConfig) -> Option<Self> {
        let keep = [
            roi.x0().min(size[0])..roi.x1().min(size[0]),
            roi.y0().min(size[1])..roi.y1().min(size[1]),
        ];
        if keep.iter().any(Range::is_empty) {
            return None;
        }

        // A crop that starts on an even pixel has the half-resolution level of
        // the whole image.
        let half_level = has_half_level(cfg.scale, size);
        let step = if half_level { 2 } else { 1 };
        let margin = margin(cfg, half_level);
        let crop = [0, 1].map(|axis| {
            let start = keep[axis].start.saturating_sub(margin) / step * step;
            let end = (keep[axis].end + margin).next_multiple_of(step);
            start..end.min(size[axis])
        });
        Some(Self {
            keep,
            crop,
            half_level,
        })
    }

    /// Map a position in the crop to the image.
    pub(crate) fn to_image(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        [x + self.crop[0].start as f32, y + self.crop[1].start as f32]
    }

    /// Whether the position `xy` in the crop lies in the ROI.
    pub(crate) fn keeps(&self, xy: [f32; 2]) -> bool {
        let inside = |v: f32, range: &Range<usize>| v >= range.start as f32 && v < range.end as f32;
        let [x, y] = self.to_image(xy);
        inside(x, &self.keep[0]) && inside(y, &self.keep[1])
    }
}

/// Distance in input pixels from a corner to the farthest pixel that can
/// change it.
fn margin(cfg: &DetectorConfig, half_level: bool) -> usize {
    // The detector's reach around a peak and its own localizer's radius, in
    // working pixels.
    let detector = (NMS_RADIUS + RING_RADIUS) as f64;
    let localizer = f64::from(CenterOfMassRefiner.radius());
    // The image refiner's patch and largest move, in input pixels.
    let (refiner, max_offset) = match cfg.refiner {
        Some(ImageRefiner::SaddlePoint(saddle)) => (
            f64::from(saddle.radius),
            f64::from(SaddlePointRefiner::MAX_OFFSET),
        ),
        None => (0.0, 0.0),
    };
    let upscale = f64::from(cfg.scale.upscale());

    // A peak is detected this far inside the border of the working image.
    let border = detector + refiner.max(localizer);
    let reach = if half_level {
        // The search window around its seed, then the reach of the seed.
        let search = f64::from(2.0 * SEED_RADIUS).max(border + f64::from(MIN_SEARCH));
        search + (detector + localizer + 1.0) * 2.0
    } else {
        border
    };
    // Bilinear sampling reads one pixel more.
    let peak = (reach / upscale).max(max_offset + refiner) + 1.0;
    // The corner lies off its peak, and so does one it may merge with.
    let offset = max_offset.max(localizer / upscale);
    let detection = peak + 2.0 * offset + f64::from(MERGE_RADIUS);
    // The widest orientation fit, DiskFit, reads 8.5 working pixels around the
    // corner's final position.
    let orientation = 8.5 / upscale + 1.0;
    detection.max(orientation).ceil() as usize
}
