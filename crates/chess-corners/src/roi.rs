//! The crop that detection inside a region of interest runs on.
//!
//! [`crate::Detector::detect_u8_roi`] runs the whole pipeline on a crop and
//! keeps the corners inside the ROI. The crop extends past the ROI by the
//! farthest pixel any stage reads for such a corner, so that the pipeline sees
//! there what it sees in the whole image.

// Every setting widens the margin, the deprecated ones too.
#![allow(deprecated)]

use core::ops::Range;

use chess_corners_core::{ChessDetector, DenseDetector, RadonDetector, Roi};

use crate::multiscale::MIN_SEARCH;
use crate::{
    DetectionStrategy, DetectorConfig, ImageRefiner, MultiscaleConfig, NoiseLevel, Uncertainty,
};

/// Where detection inside an ROI runs and which corners it keeps, in pixels
/// of the image, as `[x, y]` ranges.
pub(crate) struct RoiCrop {
    /// The ROI clamped to the image.
    keep: [Range<usize>; 2],
    /// The pixels the pipeline runs on.
    pub(crate) crop: [Range<usize>; 2],
    /// The config it runs with there.
    pub(crate) cfg: DetectorConfig,
}

impl RoiCrop {
    /// The crop for `roi` of `img`, a `size = [width, height]` image that
    /// `cfg` detects on. `None` when `roi` has no pixel in the image.
    pub(crate) fn new(
        roi: Roi,
        img: &[u8],
        size: [usize; 2],
        cfg: &DetectorConfig,
    ) -> Option<Self> {
        let keep = [
            roi.x0().min(size[0])..roi.x1().min(size[0]),
            roi.y0().min(size[1])..roi.y1().min(size[1]),
        ];
        if keep.iter().any(Range::is_empty) {
            return None;
        }

        let mut cfg = *cfg;
        // As many pyramid levels as the whole image has, although the crop
        // may be smaller than `min_size`.
        let level_count = pyramid_levels(size, &cfg);
        if let MultiscaleConfig::Pyramid {
            levels, min_size, ..
        } = &mut cfg.multiscale
        {
            (*levels, *min_size) = (level_count, 0);
        }
        whole_image_noise(&mut cfg, img, size);

        // A crop that starts on a multiple of the coarsest pixel has the
        // pyramid of the whole image.
        let step = 1usize << (level_count - 1);
        let margin = margin(&cfg, step);
        let crop = keep.clone().map(|range| {
            let end = range.end.saturating_add(margin).div_ceil(step);
            range.start.saturating_sub(margin) / step * step..end.saturating_mul(step)
        });
        let crop = [
            crop[0].start..crop[0].end.min(size[0]),
            crop[1].start..crop[1].end.min(size[1]),
        ];
        Some(Self { keep, crop, cfg })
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

/// The noise level behind the position covariance is that of the whole image.
fn whole_image_noise(cfg: &mut DetectorConfig, img: &[u8], size: [usize; 2]) {
    let estimate = Uncertainty::Propagated {
        noise: NoiseLevel::Estimate,
    };
    if cfg.uncertainty == estimate {
        cfg.uncertainty = match chess_corners_core::estimate_noise_sigma_u8(img, size[0], size[1]) {
            Some(sigma) => Uncertainty::Propagated {
                noise: NoiseLevel::Known(sigma),
            },
            None => Uncertainty::Off,
        };
    }
}

/// Number of levels `box_image_pyramid::build_pyramid` gives an image of
/// `size` input pixels under `cfg`; at least 1.
fn pyramid_levels(size: [usize; 2], cfg: &DetectorConfig) -> u8 {
    let MultiscaleConfig::Pyramid {
        levels, min_size, ..
    } = cfg.multiscale
    else {
        return 1;
    };
    let short_side = size[0].min(size[1]);
    let mut side = short_side.saturating_mul(cfg.upscale.effective_factor() as usize) / 2;
    let mut count = 1;
    while count < levels && side >= min_size.max(1) {
        side /= 2;
        count += 1;
    }
    count
}

/// Distance in input pixels from a corner to the farthest pixel that can
/// change it, on a pyramid whose coarsest pixel is `step` working pixels wide.
fn margin(cfg: &DetectorConfig, step: usize) -> usize {
    // The detector's reach around a peak and its own localizer's radius, in
    // working pixels.
    let (detector, localizer) = match &cfg.strategy {
        DetectionStrategy::Chess(_) => {
            let params = cfg.chess_params();
            let border = ChessDetector.roi_border(&params);
            (
                f64::from(border) + f64::from(params.ring_radius()),
                f64::from(params.center_of_mass.radius),
            )
        }
        DetectionStrategy::Radon(radon) => {
            let border = RadonDetector.roi_border(&cfg.radon_detector_params());
            (
                f64::from(border) + f64::from(radon.response_blur_radius),
                1.0,
            )
        }
    };
    // The image refiner's window and largest move, in input pixels.
    let (refiner, max_offset) = match cfg.refiner {
        Some(ImageRefiner::SaddlePoint(saddle)) => {
            let radius = f64::from(saddle.radius);
            (radius, f64::from(saddle.max_offset).min(radius + 0.5))
        }
        None => (0.0, 0.0),
    };
    let upscale = f64::from(cfg.upscale.effective_factor());

    // A peak is detected this far inside the border of the working image.
    let border = detector + refiner.max(localizer);
    let reach = match cfg.multiscale {
        MultiscaleConfig::Pyramid {
            refinement_radius, ..
        } if step > 1 => {
            // The search window around its seed, then the reach of the seed.
            let step = step as f64;
            let search = (f64::from(refinement_radius) * step).max(border + f64::from(MIN_SEARCH));
            search + (detector + localizer + 1.0) * step
        }
        _ => border,
    };
    // Bilinear sampling reads one pixel more.
    let peak = (reach / upscale).max(max_offset + refiner) + 1.0;
    // The corner lies off its peak, and so does one it may merge with.
    let offset = max_offset.max(localizer / upscale);
    let detection = peak + 2.0 * offset + f64::from(cfg.merge_radius);
    // The widest orientation fit, DiskFit, reads 8.5 working pixels around the
    // corner's final position.
    let orientation = 8.5 / upscale + 1.0;
    detection.max(orientation).ceil() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UpscaleConfig;
    use box_image_pyramid::{build_pyramid, ImageBuffer, PyramidBuffers};

    /// [`pyramid_levels`] is the number `build_pyramid` builds.
    #[test]
    fn level_count_is_that_of_the_built_pyramid() {
        for (w, h) in [(1, 1), (31, 64), (64, 100), (127, 300), (257, 256)] {
            for (levels, min_size) in [(1, 0), (2, 64), (3, 16), (5, 32), (9, 0), (255, 1)] {
                for factor in [1, 3] {
                    let mut cfg = DetectorConfig::chess()
                        .with_multiscale(MultiscaleConfig::pyramid(levels, min_size, 3));
                    if factor > 1 {
                        cfg = cfg.with_upscale(UpscaleConfig::fixed(factor));
                    }
                    let k = factor as usize;
                    let image = ImageBuffer::new(w * k, h * k);
                    let params = cfg.coarse_to_fine_params().unwrap().pyramid;
                    let mut buffers = PyramidBuffers::default();
                    let built = build_pyramid(image.as_view(), &params, &mut buffers);
                    assert_eq!(
                        usize::from(pyramid_levels([w, h], &cfg)),
                        built.levels.len().max(1),
                        "{w}x{h}, {levels} levels of {min_size} px, upscaled {factor}x"
                    );
                }
            }
        }
    }
}
