//! Unified corner detection (single or multiscale).
//!
//! This module implements the coarse-to-fine detector used by the
//! `chess-corners` facade. It can:
//!
//! - run a single-scale detection when `pyramid.num_levels <= 1` or the
//!   image is too small for a second level, or
//! - build an image pyramid, find seeds on the smallest level, and detect
//!   around each seed in the base image (coarse-to-fine) before merging
//!   duplicates.
//!
//! The detector may run on an upscaled copy of the input
//! ([`FrameImages`]). Its peaks are mapped to the input before the image
//! refiner runs, so image refinement and merging are in input pixels; only the
//! orientation fit samples the upscaled copy again.
//!
//! [`detect_with_buffers`] is the one way in, called by
//! [`crate::Detector::detect_u8`].
#![allow(deprecated)]

use crate::diagnostics::{DetectionReport, SearchReport, SearchedResponse};
use crate::roi::RoiCrop;
use crate::{DetectionStrategy, DetectorConfig, ImageRefiner, OnRefinerReject};
use box_image_pyramid::{build_pyramid, PyramidBuffers, PyramidParams};
use chess_corners_core::{
    describe_corners, merge_corners_simple, CenterOfMassRefiner, ChessBuffers, ChessDetector,
    ChessParams, Corner, CornerDescriptor, CornerRefiner, FrameMap, ImageView, Refiner,
    RefinerKind, ResponseMap,
};

/// Bridge from `chess_corners_core::ImageView` to `box_image_pyramid::ImageView`.
fn to_pyramid_view(v: ImageView<'_>) -> box_image_pyramid::ImageView<'_> {
    // invariant: v was already validated as a coherent ImageView, so the pyramid view cannot fail.
    box_image_pyramid::ImageView::new(v.width(), v.height(), v.data()).unwrap()
}
#[cfg(feature = "tracing")]
use tracing::info_span;

/// Parameters controlling the coarse-to-fine multiscale detector.
///
/// The default keeps `num_levels = 1`, so callers start in the single-scale
/// regime unless they explicitly opt into a pyramid.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub(crate) struct CoarseToFineParams {
    /// Image pyramid shape and construction parameters.
    pub pyramid: PyramidParams,
    /// ROI radius at the coarse level (ignored when `pyramid.num_levels <= 1`).
    /// Expressed in coarse-level pixels and automatically scaled to the base
    /// image, with a minimum enforced so the ROI searches at least
    /// [`MIN_SEARCH`] around the seed.
    pub refinement_radius: u32,
}

impl Default for CoarseToFineParams {
    fn default() -> Self {
        Self {
            pyramid: PyramidParams::default(),
            // Smaller coarse-level ROI around each coarse prediction. With the
            // default 3-level pyramid this maps to roughly a 12px radius
            // (~25px window) at the base resolution.
            refinement_radius: 3,
        }
    }
}

/// The images of one frame: the caller's `input`, and the `detection` image
/// the detector and the orientation fit read — the input itself, or a
/// copy of it upscaled `upscale` times.
#[derive(Clone, Copy)]
pub(crate) struct FrameImages<'a> {
    input: ImageView<'a>,
    detection: ImageView<'a>,
    upscale: u32,
    /// Set when `input` is the crop of an ROI: only the corners inside the
    /// ROI are described and returned.
    roi: Option<&'a RoiCrop>,
}

impl<'a> FrameImages<'a> {
    /// Detect on the input itself.
    pub(crate) fn unscaled(input: ImageView<'a>) -> Self {
        Self {
            input,
            detection: input,
            upscale: 1,
            roi: None,
        }
    }

    /// Detect on `detection`, the input upscaled `upscale` times.
    pub(crate) fn upscaled(input: ImageView<'a>, detection: ImageView<'a>, upscale: u32) -> Self {
        Self {
            input,
            detection,
            upscale,
            roi: None,
        }
    }

    /// The same images, `input` being the crop of `roi` when it is set.
    pub(crate) fn with_roi(self, roi: Option<&'a RoiCrop>) -> Self {
        Self { roi, ..self }
    }

    /// The map between the input (coarse) and the detection image (fine).
    fn map(&self) -> FrameMap {
        FrameMap::new(self.upscale as f32)
    }

    /// The frame of the response to `image`, which is the detection image
    /// sampled at `scale`.
    fn response_frame(&self, image: ImageView<'_>, scale: f32) -> ResponseFrame {
        let scale = self.upscale as f32 * scale;
        ResponseFrame {
            size: [image.width(), image.height()],
            scale,
            origin: FrameMap::new(scale).to_coarse([0.0, 0.0])[0],
        }
    }
}

/// The refiners that give detected peaks their final position: `refiner`,
/// and the `fallback` that localizes the peaks `refiner` rejects or does not
/// converge on (the center of mass under
/// [`OnRefinerReject::KeepCenterOfMass`]).
struct FinalRefiner {
    refiner: Refiner,
    fallback: Option<Refiner>,
}

impl FinalRefiner {
    /// Patch half-width the refiners need around a seed.
    fn radius(&self) -> i32 {
        let fallback = self.fallback.as_ref().map_or(0, |f| f.radius());
        self.refiner.radius().max(fallback)
    }
}

// ---------------------------------------------------------------------------
// Shared coarse-to-fine pipeline
// ---------------------------------------------------------------------------

/// An ROI `(x0, y0, x1, y1)` of the detection image, half-open, in pixels.
type RoiBounds = (i32, i32, i32, i32);

/// Least distance from a projected seed, in base-image pixels, at which an
/// ROI still finds peaks: more than one pixel of a half-resolution level. On
/// noisy, low-contrast boards a distance of 2 loses corners single-scale
/// detection finds; one above 2.5 gains none and finds more texture.
pub(crate) const MIN_SEARCH: f32 = 2.5;

/// Carves the base-image ROI around each coarse seed.
struct RoiCarver {
    /// Between the seeds' pyramid level (coarse) and the base image (fine).
    level: FrameMap,
    /// Half-width of the ROI, at most the longer image side.
    reach: f32,
    width: i32,
    height: i32,
}

impl RoiCarver {
    /// `scale` is the pyramid level's size relative to `base`; `border` the
    /// margin inside the ROI where no peak is found.
    fn new(base: ImageView<'_>, scale: f32, border: i32, refinement_radius: u32) -> Self {
        let inv_scale = 1.0 / scale;
        let (width, height) = (base.width() as i32, base.height() as i32);
        Self {
            level: FrameMap::new(inv_scale),
            reach: (refinement_radius as f32 * inv_scale)
                .max(border as f32 + MIN_SEARCH)
                .min(width.max(height) as f32),
            width,
            height,
        }
    }

    /// The pixels within `reach` of the seed, clamped to the image. The seed
    /// of a pyramid level projects between base pixels, so the ROI is
    /// centred on that position rather than on a pixel.
    fn roi(&self, seed: &Corner) -> RoiBounds {
        let range = |centre: f32, size: i32| {
            let first = (centre - self.reach).ceil() as i32;
            let last = (centre + self.reach).floor() as i32;
            (first.max(0), (last + 1).min(size))
        };
        let [x, y] = self.level.to_fine([seed.x, seed.y]);
        let ((x0, x1), (y0, y1)) = (range(x, self.width), range(y, self.height));
        (x0, y0, x1, y1)
    }
}

// ---------------------------------------------------------------------------
// Per-frame detection stages
// ---------------------------------------------------------------------------

/// The detection stages one frame runs: full-view detection, coarse seeding,
/// and detection around the seeds. The refiner and `buffers` are reused across
/// every ROI, matching the "no per-corner allocation" contract; under `rayon`
/// the ROIs run in parallel jobs, each with buffers and a refiner of its own.
struct FrameStages<'a> {
    pass: DetectionPass<'a>,
    buffers: &'a mut ChessBuffers,
    refiner: FinalRefiner,
    /// Where the stages count what they drop, when someone asked.
    report: Option<&'a mut DetectionReport>,
}

/// What every detection on one frame shares: everything but the scratch, so
/// one value serves every ROI and every worker.
struct DetectionPass<'a> {
    settings: &'a Settings,
    images: FrameImages<'a>,
    /// Extra margin the refiners need around a peak.
    refine_border: i32,
    /// Count what the stages drop.
    counts: bool,
}

/// The corners of one search, and its counts when the pass keeps them.
type Found = (Vec<Corner>, Option<SearchReport>);

impl DetectionPass<'_> {
    /// The peaks of `response`.
    fn peaks(&self, response: &ResponseMap, refine_border: i32) -> Found {
        let params = &self.settings.params;
        if !self.counts {
            let peaks = ChessDetector.detect_corners(response, params, refine_border);
            return (peaks, None);
        }
        let (peaks, isolated) =
            ChessDetector.detect_corners_counting_isolated(response, params, refine_border);
        let report = SearchReport {
            strongest_response: response.data().iter().copied().fold(0.0, f32::max),
            threshold: params.threshold,
            candidates: peaks.len() + isolated,
            removed_isolated: isolated,
            ..SearchReport::default()
        };
        (peaks, Some(report))
    }

    /// Give the peaks of `response` their final position, in the input frame.
    /// `origin` is the pixel of the detection image the response starts at.
    fn localize(
        &self,
        peaks: Vec<Corner>,
        response: &ResponseMap,
        origin: [i32; 2],
        refiner: &mut FinalRefiner,
    ) -> Vec<Corner> {
        let frame = self.images.map().with_origin(origin);
        let fallback = refiner.fallback.as_mut();
        ChessDetector.localize_peaks(
            peaks,
            response,
            self.images.input,
            frame,
            &mut refiner.refiner,
            fallback.map(|f| f as &mut dyn CornerRefiner),
        )
    }

    /// Corners of the whole detection image: response → peaks →
    /// localization. Positions are in the input frame.
    fn full(&self, buffers: &mut ChessBuffers, refiner: &mut FinalRefiner) -> Found {
        let params = &self.settings.params;
        let response = ChessDetector.compute_response(self.images.detection, params, buffers);
        let (peaks, report) = self.peaks(response, self.refine_border);
        (self.localize(peaks, response, [0, 0], refiner), report)
    }

    /// Corners of the tile `roi` of the detection image: response → peaks →
    /// localization. Positions are in the input frame.
    fn tile(
        &self,
        buffers: &mut ChessBuffers,
        refiner: &mut FinalRefiner,
        roi: RoiBounds,
    ) -> Found {
        let params = &self.settings.params;
        let detection = self.images.detection;
        let response = ChessDetector.compute_response_patch(detection, roi, params, buffers);
        let (peaks, report) = self.peaks(response, self.refine_border);
        (
            self.localize(peaks, response, [roi.0, roi.1], refiner),
            report,
        )
    }
}

impl<'a> FrameStages<'a> {
    fn new(
        images: FrameImages<'a>,
        settings: &'a Settings,
        buffers: &'a mut ChessBuffers,
        report: Option<&'a mut DetectionReport>,
    ) -> Self {
        let refiner = settings.refiner();
        Self {
            pass: DetectionPass {
                settings,
                images,
                refine_border: refiner.radius(),
                counts: report.is_some(),
            },
            buffers,
            refiner,
            report,
        }
    }

    /// Margin inside an ROI's border where no peak is found.
    fn roi_border(&self) -> i32 {
        ChessDetector.roi_border(&self.pass.settings.params) + self.pass.refine_border
    }

    /// Corners of the whole detection image.
    fn detect(&mut self) -> Vec<Corner> {
        let (corners, search) = self.pass.full(self.buffers, &mut self.refiner);
        self.report_search(search, &corners, self.pass.images.detection, 1.0);
        corners
    }

    /// Report the search of the whole of `image`, the detection image sampled
    /// at `scale`, which found `corners`.
    fn report_search(
        &mut self,
        search: Option<SearchReport>,
        corners: &[Corner],
        image: ImageView<'_>,
        scale: f32,
    ) {
        if let (Some(report), Some(search)) = (&mut self.report, search) {
            let frame = self.pass.images.response_frame(image, scale);
            report.search = search.on_image(&frame).finding(corners);
        }
    }

    /// The corners of the pyramid level `level`, in its own frame, placed by
    /// the center of mass. They only place ROIs, which find and
    /// localize the corners themselves, so the image refiner does not run: a
    /// peak it rejected here would lose the corner.
    /// `scale` is the level's size relative to the detection image.
    fn seeds(&mut self, level: ImageView<'_>, scale: f32) -> Vec<Corner> {
        let settings = self.pass.settings;
        let response = ChessDetector.compute_response(level, &settings.params, self.buffers);
        let (peaks, search) = self.pass.peaks(response, 0);
        let mut center_of_mass = settings.center_of_mass();
        let seeds = ChessDetector.localize_peaks(
            peaks,
            response,
            level,
            FrameMap::IDENTITY,
            &mut center_of_mass,
            None,
        );
        self.report_search(search, &seeds, level, scale);
        seeds
    }

    /// Corners of every tile of `rois`, in ROI order.
    fn detect_rois(&mut self, rois: &[RoiBounds]) -> Vec<Corner> {
        let pass = &self.pass;
        // Each ROI's corners depend only on its pixels, so a parallel job
        // with fresh buffers and refiner returns what the frame's own would;
        // `collect` keeps seed order.
        #[cfg(feature = "rayon")]
        let per_roi: Vec<Found> = {
            use rayon::prelude::*;
            rois.par_iter()
                .map_init(
                    || (ChessBuffers::default(), pass.settings.refiner()),
                    |(buffers, refiner), &roi| pass.tile(buffers, refiner, roi),
                )
                .collect()
        };
        #[cfg(not(feature = "rayon"))]
        let per_roi = {
            let (buffers, refiner) = (&mut *self.buffers, &mut self.refiner);
            rois.iter().map(|&roi| pass.tile(buffers, refiner, roi))
        };
        let mut corners = Vec::new();
        let mut windows: Option<SearchReport> = None;
        for (found, counts) in per_roi {
            corners.extend(found);
            if let Some(counts) = counts {
                windows = Some(windows.map_or(counts, |w| w.plus(counts)));
            }
        }
        if let (Some(report), Some(windows)) = (&mut self.report, windows) {
            let frame = pass.images.response_frame(pass.images.detection, 1.0);
            report.window_search = Some(windows.on_image(&frame).finding(&corners));
        }
        corners
    }

    /// Merge `corners` (input frame) and lift them into the frame's
    /// descriptors.
    fn finish(self, mut corners: Vec<Corner>) -> Vec<CornerDescriptor> {
        let DetectionPass {
            settings, images, ..
        } = self.pass;
        let found = corners.len();
        let mut merged = merge_corners_simple(&mut corners, settings.merge_radius);
        if let Some(report) = self.report {
            report.merged_duplicates = found - merged.len();
            report.corners = merged.len();
        }
        if let Some(roi) = images.roi {
            merged.retain(|c| roi.keeps([c.x, c.y]));
        }
        settings.describe(&images, merged)
    }
}

/// The pixels of a response map and where they lie on the input image.
pub(crate) struct ResponseFrame {
    /// Width and height of the map.
    pub(crate) size: [usize; 2],
    /// Map pixels per input pixel.
    pub(crate) scale: f32,
    /// Input coordinate, in x and in y, of the map's pixel 0.
    pub(crate) origin: f32,
}

/// What the stages read of a [`DetectorConfig`], lowered to core types once
/// per frame.
struct Settings {
    params: ChessParams,
    /// The image refiner that gives the peaks their final position instead of
    /// the center of mass.
    image_refiner: Option<RefinerKind>,
    /// What happens to a peak the image refiner rejects.
    on_refiner_reject: OnRefinerReject,
    /// Merge radius, in input-image pixels.
    merge_radius: f32,
}

impl Settings {
    fn new(cfg: &DetectorConfig) -> Self {
        let DetectionStrategy::Chess(chess) = cfg.strategy;
        Self {
            params: cfg.chess_params(),
            image_refiner: cfg.refiner.map(|refiner| match refiner {
                ImageRefiner::SaddlePoint(cfg) => RefinerKind::SaddlePoint(cfg),
            }),
            on_refiner_reject: chess.on_refiner_reject,
            merge_radius: cfg.merge_radius,
        }
    }

    /// The detector's own localizer.
    fn center_of_mass(&self) -> Refiner {
        Refiner::CenterOfMass(CenterOfMassRefiner::new(self.params.center_of_mass))
    }

    /// The refiner that gives the detected peaks their final position: the
    /// image refiner when one is set, else the detector's own.
    fn refiner(&self) -> FinalRefiner {
        match &self.image_refiner {
            None => FinalRefiner {
                refiner: self.center_of_mass(),
                fallback: None,
            },
            Some(kind) => FinalRefiner {
                refiner: Refiner::from_kind(kind.clone()),
                fallback: match self.on_refiner_reject {
                    OnRefinerReject::Drop => None,
                    OnRefinerReject::KeepCenterOfMass => Some(self.center_of_mass()),
                },
            },
        }
    }

    /// Lift merged corners into descriptors. The orientation is fitted on the
    /// detection image, whose ring support the corner was detected with (per
    /// [`describe_corners`]); positions are those of the input.
    fn describe(&self, images: &FrameImages<'_>, corners: Vec<Corner>) -> Vec<CornerDescriptor> {
        let map = images.map();
        let positions: Vec<[f32; 2]> = corners.iter().map(|c| [c.x, c.y]).collect();
        let mut on_detection = corners;
        for c in &mut on_detection {
            [c.x, c.y] = map.to_fine([c.x, c.y]);
        }
        let detection = images.detection;
        let mut descriptors = describe_corners(
            detection.data(),
            detection.width(),
            detection.height(),
            self.params.ring_radius(),
            on_detection,
            self.params.orientation_method,
        );
        for (d, xy) in descriptors.iter_mut().zip(positions) {
            [d.x, d.y] = xy;
        }
        descriptors
    }
}

/// The smallest pyramid level of `base` and its scale. `None` when no
/// pyramid is requested, or the image is too small to be halved (its short
/// side is below `2 * min_size`).
fn coarsest_level<'a>(
    base: ImageView<'a>,
    multiscale: Option<&CoarseToFineParams>,
    buffers: &'a mut PyramidBuffers,
) -> Option<(ImageView<'a>, f32)> {
    let pyramid = build_pyramid(to_pyramid_view(base), &multiscale?.pyramid, buffers);
    let level = pyramid.levels.into_iter().next_back()?;
    // invariant: the pyramid has validated its level's dimensions.
    let view = ImageView::from_u8_slice(level.img.width, level.img.height, level.img.data).unwrap();
    (level.scale < 1.0).then_some((view, level.scale))
}

/// Detect the corners of `images` with `cfg`. `report` receives what each
/// stage dropped.
///
/// Searches the whole detection image when `cfg` has no pyramid, or the
/// pyramid has no level below the detection image (one level requested, or
/// the image too small to halve); otherwise finds seeds on the coarsest
/// level and detects inside a base-image ROI around each. Then merges
/// duplicates and produces descriptors.
pub(crate) fn detect_with_buffers(
    images: FrameImages<'_>,
    cfg: &DetectorConfig,
    pyramid_buffers: &mut PyramidBuffers,
    chess_buffers: &mut ChessBuffers,
    report: Option<&mut DetectionReport>,
) -> Vec<CornerDescriptor> {
    let multiscale = cfg.coarse_to_fine_params();
    let multiscale = multiscale.as_ref();
    let settings = Settings::new(cfg);
    let base = images.detection;
    let mut stages = FrameStages::new(images, &settings, chess_buffers, report);

    let level = coarsest_level(base, multiscale, pyramid_buffers);
    let Some((cf, (coarse_view, scale))) = multiscale.zip(level) else {
        let corners = stages.detect();
        return stages.finish(corners);
    };

    // --- Coarse-to-fine path ---

    #[cfg(feature = "tracing")]
    let coarse_span = info_span!(
        "coarse_detect",
        w = coarse_view.width(),
        h = coarse_view.height()
    )
    .entered();
    let seeds = stages.seeds(coarse_view, scale);
    #[cfg(feature = "tracing")]
    drop(coarse_span);

    if seeds.is_empty() {
        return Vec::new();
    }

    let carver = RoiCarver::new(base, scale, stages.roi_border(), cf.refinement_radius);

    #[cfg(feature = "tracing")]
    let refine_span = info_span!("refine", seeds = seeds.len(), roi_r = carver.reach).entered();

    let rois: Vec<RoiBounds> = seeds.iter().map(|c| carver.roi(c)).collect();
    let corners = stages.detect_rois(&rois);

    #[cfg(feature = "tracing")]
    drop(refine_span);

    #[cfg(feature = "tracing")]
    let _merge_span = info_span!(
        "merge",
        merge_radius = settings.merge_radius,
        candidates = corners.len()
    )
    .entered();
    stages.finish(corners)
}

/// The response map [`detect_with_buffers`] searches as a whole: that of the
/// smallest pyramid level, or of the detection image when there is no pyramid.
pub(crate) fn searched_response(images: FrameImages<'_>, cfg: &DetectorConfig) -> SearchedResponse {
    let base = images.detection;
    let multiscale = cfg.coarse_to_fine_params();
    let mut pyramid = PyramidBuffers::default();
    let level = coarsest_level(base, multiscale.as_ref(), &mut pyramid);
    let (image, scale) = level.unwrap_or((base, 1.0));
    let mut buffers = ChessBuffers::default();
    ChessDetector.compute_response(image, &cfg.chess_params(), &mut buffers);
    SearchedResponse::new(buffers.response, &images.response_frame(image, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MultiscaleConfig;
    use box_image_pyramid::ImageBuffer;

    #[test]
    fn default_coarse_to_fine_config_is_single_scale() {
        let cfg = CoarseToFineParams::default();
        assert_eq!(cfg.pyramid.num_levels, 1);
        assert_eq!(cfg.pyramid.min_size, 128);
        assert_eq!(cfg.refinement_radius, 3);
    }

    #[test]
    fn coarse_to_fine_trace_reports_timings() {
        let buf = ImageBuffer::new(32, 32);
        let view = ImageView::from_u8_slice(buf.width, buf.height, &buf.data)
            .expect("dimensions must match");
        let cfg = DetectorConfig::default();
        let mut pyramid = PyramidBuffers::default();
        let mut chess_buffers = ChessBuffers::default();
        let corners = detect_with_buffers(
            FrameImages::unscaled(view),
            &cfg,
            &mut pyramid,
            &mut chess_buffers,
            None,
        );
        assert!(corners.is_empty());
    }

    /// The ROI is centred on the seed's position in the base image: pixel
    /// `c` of a level at 1/k covers base pixels `k·c .. k·c + k`.
    #[test]
    fn roi_is_centred_on_the_projected_seed() {
        let pixels = vec![0u8; 400 * 300];
        let base = ImageView::from_u8_slice(400, 300, &pixels).unwrap();
        for k in [2, 4, 8] {
            let carver = RoiCarver::new(base, 1.0 / k as f32, 4, 3);
            let (x0, y0, x1, y1) = carver.roi(&Corner::new(12.0, 15.0, 1.0));
            assert_eq!(x0 + x1, 2 * 12 * k + k, "1/{k}");
            assert_eq!(y0 + y1, 2 * 15 * k + k, "1/{k}");
            // It searches at least the refinement radius less the margin,
            // and at least `MIN_SEARCH`.
            let search = (x1 - x0) as f32 / 2.0 - 4.0;
            assert!(search >= MIN_SEARCH.max(3.0 * k as f32 - 4.0), "1/{k}");
        }
    }

    #[test]
    fn roi_is_clamped_to_the_image() {
        let pixels = vec![0u8; 40 * 30];
        let base = ImageView::from_u8_slice(40, 30, &pixels).unwrap();
        let roi = |radius, x, y| RoiCarver::new(base, 0.5, 4, radius).roi(&Corner::new(x, y, 1.0));
        assert_eq!(roi(5, 0.0, 14.0), (0, 19, 11, 30));
        for huge in [40, i32::MAX as u32, u32::MAX] {
            assert_eq!(roi(huge, 19.0, 0.0), (0, 0, 40, 30));
        }
    }

    /// Coarse-to-fine detection returns corners of the single-scale one: an
    /// image refiner fits both in the same frame, so bit for bit, and no
    /// seed is lost to it — a corner the pyramid finds without the refiner is
    /// found with it whenever single-scale detection finds it.
    #[test]
    fn pyramid_corners_are_single_scale_corners() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testimages");
        for name in ["small.png", "mid.png", "large.png"] {
            let img = image::open(format!("{path}/{name}")).unwrap().to_luma8();
            let detect = |cfg: DetectorConfig| {
                crate::Detector::new(cfg.without_orientation())
                    .unwrap()
                    .detect_u8(img.as_raw(), img.width(), img.height())
                    .unwrap()
            };
            let distance = |c: &CornerDescriptor, all: &[CornerDescriptor]| {
                let d = all.iter().map(|o| (o.x - c.x).hypot(o.y - c.y));
                d.fold(f32::INFINITY, f32::min)
            };
            let refined = |cfg: DetectorConfig| cfg.with_refiner(ImageRefiner::saddle_point());
            let single = detect(DetectorConfig::chess());
            let pyramid = detect(
                DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default()),
            );
            assert!(
                pyramid.iter().all(|c| distance(c, &single) < 1e-3),
                "{name}"
            );

            let single = detect(refined(DetectorConfig::chess()));
            let refined_pyramid = detect(refined(
                DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default()),
            ));
            assert!(
                refined_pyramid.iter().all(|c| distance(c, &single) == 0.0),
                "{name}"
            );
            for c in &single {
                if distance(c, &pyramid) < 1.0 {
                    assert!(distance(c, &refined_pyramid) < 1.0, "{name}: {c:?}");
                }
            }
        }
    }
}
