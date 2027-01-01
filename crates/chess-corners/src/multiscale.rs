//! The detection pipeline, at one or two resolutions.
//!
//! It searches the whole detection image: the input, or an enlarged copy of it
//! ([`FrameImages`]). With [`SearchScale::Half`] it searches a half-resolution
//! copy instead, and then detects around each seed found there at full
//! resolution (coarse-to-fine). Duplicates are merged in both cases.
//!
//! Peaks are mapped to the input before the image refiner runs, so image
//! refinement and merging are in input pixels; only the orientation fit
//! samples the enlarged copy again.
//!
//! [`detect_with_buffers`] is the one way in, called by
//! [`crate::Detector::detect_u8`].

use crate::diagnostics::{DetectionReport, SearchReport, SearchedResponse};
use crate::roi::RoiCrop;
use crate::{DetectorConfig, ImageRefiner, OnReject, SearchScale};
use box_image_pyramid::{build_pyramid, PyramidBuffers, PyramidParams};
use chess_corners_core::internal::{
    chess_response_u8_into, chess_response_u8_patch_into, localize_peaks, merge_corners,
    search_peaks, CenterOfMassRefiner, CornerRefiner, FrameMap, Refiner, MERGE_RADIUS, NMS_RADIUS,
};
use chess_corners_core::{
    chess_response_u8, describe_corners, Corner, CornerDescriptor, ImageView, ResponseMap, Roi,
    SaddlePointRefiner,
};

/// Least length of the shorter side of a half-resolution level, in its pixels.
const MIN_HALF_SIDE: usize = 128;

/// Distance around a seed that is searched at full resolution, in pixels of
/// the half-resolution level; see [`RoiCarver`].
pub(crate) const SEED_RADIUS: f32 = 3.0;

/// Bridge from `chess_corners_core::ImageView` to `box_image_pyramid::ImageView`.
fn to_pyramid_view(v: ImageView<'_>) -> box_image_pyramid::ImageView<'_> {
    // invariant: v was already validated as a coherent ImageView, so the pyramid view cannot fail.
    box_image_pyramid::ImageView::new(v.width(), v.height(), v.data()).unwrap()
}
#[cfg(feature = "tracing")]
use tracing::info_span;

/// The response maps of a frame, kept for the next one.
#[derive(Default)]
pub(crate) struct ResponseBuffers {
    /// The response of the image searched as a whole.
    image: ResponseMap,
    /// The response of the window around a seed; separate, so that windows do
    /// not shrink the other map between two frames.
    window: ResponseMap,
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
/// converge on (the center of mass under [`OnReject::KeepCenterOfMass`]).
struct FinalRefiner {
    refiner: Refiner,
    fallback: Option<CenterOfMassRefiner>,
}

impl FinalRefiner {
    /// The image refiner when `cfg` has one, else the center of mass.
    fn new(cfg: &DetectorConfig) -> Self {
        let Some(ImageRefiner::SaddlePoint(saddle)) = cfg.refiner else {
            return Self {
                refiner: Refiner::CenterOfMass(CenterOfMassRefiner),
                fallback: None,
            };
        };
        Self {
            refiner: Refiner::SaddlePoint(SaddlePointRefiner::new(saddle.radius)),
            fallback: match saddle.on_reject {
                OnReject::Drop => None,
                OnReject::KeepCenterOfMass => Some(CenterOfMassRefiner),
            },
        }
    }

    /// Patch half-width the refiners need around a seed.
    fn radius(&self) -> i32 {
        let fallback = self.fallback.as_ref().map_or(0, |f| f.radius());
        self.refiner.radius().max(fallback)
    }
}

// ---------------------------------------------------------------------------
// Shared coarse-to-fine pipeline
// ---------------------------------------------------------------------------

/// Least distance from a projected seed, in base-image pixels, at which an
/// ROI still finds peaks: more than one pixel of a half-resolution level. On
/// noisy, low-contrast boards a distance of 2 loses corners single-scale
/// detection finds; one above 2.5 gains none and finds more texture.
pub(crate) const MIN_SEARCH: f32 = 2.5;

/// Carves the base-image ROI around each coarse seed.
struct RoiCarver {
    /// Half-width of the ROI, at most the longer image side.
    reach: f32,
    width: usize,
    height: usize,
}

impl RoiCarver {
    /// The seeds are in the frame of the half-resolution level of `base`.
    /// `border` is the margin inside the ROI where no peak is found.
    fn new(base: ImageView<'_>, border: i32) -> Self {
        let (width, height) = (base.width(), base.height());
        Self {
            reach: (2.0 * SEED_RADIUS)
                .max(border as f32 + MIN_SEARCH)
                .min(width.max(height) as f32),
            width,
            height,
        }
    }

    /// The pixels within `reach` of the seed, clamped to the image. The seed
    /// of a half-resolution level projects between base pixels, so the ROI is
    /// centred on that position rather than on a pixel. `None` when no pixel is
    /// left.
    fn roi(&self, seed: &Corner) -> Option<Roi> {
        let range = |centre: f32, size: usize| {
            // The casts turn a negative position into 0.
            let first = (centre - self.reach).ceil() as usize;
            let end = ((centre + self.reach).floor() + 1.0) as usize;
            (first, end.min(size))
        };
        let [x, y] = FrameMap::new(2.0).to_fine([seed.x, seed.y]);
        let ((x0, x1), (y0, y1)) = (range(x, self.width), range(y, self.height));
        Roi::new(x0, y0, x1, y1)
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
    buffers: &'a mut ResponseBuffers,
    refiner: FinalRefiner,
    /// Where the stages count what they drop, when someone asked.
    report: Option<&'a mut DetectionReport>,
}

/// What every detection on one frame shares: everything but the scratch, so
/// one value serves every ROI and every worker.
struct DetectionPass<'a> {
    cfg: &'a DetectorConfig,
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
        let threshold = self.cfg.threshold;
        let (peaks, isolated) = search_peaks(response, threshold, refine_border);
        if !self.counts {
            return (peaks, None);
        }
        let report = SearchReport {
            strongest_response: response.data().iter().copied().fold(0.0, f32::max),
            threshold,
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
        localize_peaks(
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
    fn full(&self, buffers: &mut ResponseBuffers, refiner: &mut FinalRefiner) -> Found {
        let response = &mut buffers.image;
        chess_response_u8_into(self.images.detection, response);
        let (peaks, report) = self.peaks(response, self.refine_border);
        (self.localize(peaks, response, [0, 0], refiner), report)
    }

    /// Corners of the tile `roi` of the detection image: response → peaks →
    /// localization. Positions are in the input frame.
    fn tile(&self, buffers: &mut ResponseBuffers, refiner: &mut FinalRefiner, roi: Roi) -> Found {
        let response = &mut buffers.window;
        chess_response_u8_patch_into(self.images.detection, roi, response);
        let (peaks, report) = self.peaks(response, self.refine_border);
        let origin = [roi.x0() as i32, roi.y0() as i32];
        (self.localize(peaks, response, origin, refiner), report)
    }
}

impl<'a> FrameStages<'a> {
    fn new(
        images: FrameImages<'a>,
        cfg: &'a DetectorConfig,
        buffers: &'a mut ResponseBuffers,
        report: Option<&'a mut DetectionReport>,
    ) -> Self {
        let refiner = FinalRefiner::new(cfg);
        Self {
            pass: DetectionPass {
                cfg,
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
        NMS_RADIUS as i32 + self.pass.refine_border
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

    /// The corners of the half-resolution `level`, in its own frame, placed by
    /// the center of mass. They only place ROIs, which find and
    /// localize the corners themselves, so the image refiner does not run: a
    /// peak it rejected here would lose the corner.
    fn seeds(&mut self, level: ImageView<'_>) -> Vec<Corner> {
        let response = &mut self.buffers.image;
        chess_response_u8_into(level, response);
        let (peaks, search) = self.pass.peaks(response, 0);
        let seeds = localize_peaks(
            peaks,
            response,
            level,
            FrameMap::IDENTITY,
            &mut CenterOfMassRefiner,
            None,
        );
        self.report_search(search, &seeds, level, 0.5);
        seeds
    }

    /// Corners of every tile of `rois`, in ROI order.
    fn detect_rois(&mut self, rois: &[Roi]) -> Vec<Corner> {
        let pass = &self.pass;
        // Each ROI's corners depend only on its pixels, so a parallel job
        // with fresh buffers and refiner returns what the frame's own would;
        // `collect` keeps seed order.
        #[cfg(feature = "rayon")]
        let per_roi: Vec<Found> = {
            use rayon::prelude::*;
            rois.par_iter()
                .map_init(
                    || (ResponseBuffers::default(), FinalRefiner::new(pass.cfg)),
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
        let DetectionPass { cfg, images, .. } = self.pass;
        let found = corners.len();
        let mut merged = merge_corners(&mut corners, MERGE_RADIUS);
        if let Some(report) = self.report {
            report.merged_duplicates = found - merged.len();
            report.corners = merged.len();
        }
        if let Some(roi) = images.roi {
            merged.retain(|c| roi.keeps([c.x, c.y]));
        }
        describe(&images, merged, cfg)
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

/// Lift merged corners into descriptors. The orientation is fitted on the
/// detection image, where the corner was detected; positions are those of the
/// input.
fn describe(
    images: &FrameImages<'_>,
    corners: Vec<Corner>,
    cfg: &DetectorConfig,
) -> Vec<CornerDescriptor> {
    let map = images.map();
    let positions: Vec<[f32; 2]> = corners.iter().map(|c| [c.x, c.y]).collect();
    let mut on_detection = corners;
    for c in &mut on_detection {
        [c.x, c.y] = map.to_fine([c.x, c.y]);
    }
    let mut descriptors = describe_corners(images.detection, on_detection, cfg.orientation);
    for (d, xy) in descriptors.iter_mut().zip(positions) {
        [d.x, d.y] = xy;
    }
    descriptors
}

/// Whether `scale` searches an image of `size` at half resolution first.
pub(crate) fn has_half_level(scale: SearchScale, size: [usize; 2]) -> bool {
    scale == SearchScale::Half && size[0].min(size[1]) / 2 >= MIN_HALF_SIDE
}

/// The half-resolution level of `images`, when `cfg` searches one.
fn half_level<'a>(
    images: &FrameImages<'a>,
    cfg: &DetectorConfig,
    buffers: &'a mut PyramidBuffers,
) -> Option<ImageView<'a>> {
    let base = images.detection;
    let wanted = images.roi.map_or_else(
        || has_half_level(cfg.scale, [base.width(), base.height()]),
        |roi| roi.half_level,
    );
    if !wanted {
        return None;
    }
    let mut params = PyramidParams::default();
    (params.num_levels, params.min_size) = (2, 1);
    let pyramid = build_pyramid(to_pyramid_view(base), &params, buffers);
    let level = pyramid.levels.into_iter().nth(1)?.img;
    // invariant: the pyramid has validated its level's dimensions.
    Some(ImageView::from_u8_slice(level.width(), level.height(), level.data()).unwrap())
}

/// Detect the corners of `images` with `cfg`. `report` receives what each
/// stage dropped.
///
/// Searches the whole detection image, or finds seeds on its half-resolution
/// level and detects inside an ROI around each. Then merges duplicates and
/// produces descriptors.
pub(crate) fn detect_with_buffers(
    images: FrameImages<'_>,
    cfg: &DetectorConfig,
    pyramid_buffers: &mut PyramidBuffers,
    response_buffers: &mut ResponseBuffers,
    report: Option<&mut DetectionReport>,
) -> Vec<CornerDescriptor> {
    let mut stages = FrameStages::new(images, cfg, response_buffers, report);

    let Some(coarse_view) = half_level(&images, cfg, pyramid_buffers) else {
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
    let seeds = stages.seeds(coarse_view);
    #[cfg(feature = "tracing")]
    drop(coarse_span);

    if seeds.is_empty() {
        return Vec::new();
    }

    let carver = RoiCarver::new(images.detection, stages.roi_border());

    #[cfg(feature = "tracing")]
    let refine_span = info_span!("refine", seeds = seeds.len(), roi_r = carver.reach).entered();

    let rois: Vec<Roi> = seeds.iter().filter_map(|c| carver.roi(c)).collect();
    let corners = stages.detect_rois(&rois);

    #[cfg(feature = "tracing")]
    drop(refine_span);

    #[cfg(feature = "tracing")]
    let _merge_span = info_span!("merge", candidates = corners.len()).entered();
    stages.finish(corners)
}

/// The response map [`detect_with_buffers`] searches as a whole: that of the
/// half-resolution level, or of the detection image when there is none.
pub(crate) fn searched_response(images: FrameImages<'_>, cfg: &DetectorConfig) -> SearchedResponse {
    let mut pyramid = PyramidBuffers::default();
    let level = half_level(&images, cfg, &mut pyramid).map(|level| (level, 0.5));
    let (image, scale) = level.unwrap_or((images.detection, 1.0));
    let response = chess_response_u8(image.data(), image.width(), image.height());
    SearchedResponse::new(response, &images.response_frame(image, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SaddlePoint;

    /// The ROI is centred on the seed's position in the base image: pixel `c`
    /// of the half-resolution level covers base pixels `2c` and `2c + 1`.
    #[test]
    fn roi_is_centred_on_the_projected_seed() {
        let pixels = vec![0u8; 400 * 300];
        let base = ImageView::from_u8_slice(400, 300, &pixels).unwrap();
        let roi = RoiCarver::new(base, 4).roi(&Corner::new(12.0, 15.0, 1.0));
        let roi = roi.unwrap();
        assert_eq!((roi.x0() + roi.x1(), roi.y0() + roi.y1()), (2 * 25, 2 * 31));
        assert!((roi.x1() - roi.x0()) as f32 / 2.0 - 4.0 >= MIN_SEARCH);
    }

    #[test]
    fn roi_is_clamped_to_the_image() {
        let pixels = vec![0u8; 40 * 30];
        let base = ImageView::from_u8_slice(40, 30, &pixels).unwrap();
        let roi = |border, x, y| {
            let roi = RoiCarver::new(base, border).roi(&Corner::new(x, y, 1.0));
            roi.map(|r| (r.x0(), r.y0(), r.x1(), r.y1())).unwrap()
        };
        // The seeds project to (0.5, 28.5) and (38.5, 0.5).
        assert_eq!(roi(4, 0.0, 14.0), (0, 22, 8, 30));
        assert_eq!(roi(255, 19.0, 0.0), (0, 0, 40, 30));
    }

    /// Coarse-to-fine detection returns corners of the full-resolution one: an
    /// image refiner fits both in the same frame, so bit for bit, and no
    /// seed is lost to it — a corner the half scale finds without the refiner
    /// is found with it whenever the full scale finds it.
    #[test]
    fn half_scale_corners_are_full_scale_corners() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testimages");
        for name in ["small.png", "mid.png", "large.png"] {
            let img = image::open(format!("{path}/{name}")).unwrap().to_luma8();
            let detect = |cfg: DetectorConfig, scale: SearchScale| {
                crate::Detector::new(cfg.with_scale(scale))
                    .unwrap()
                    .detect_u8(img.as_raw(), img.width(), img.height())
                    .unwrap()
            };
            let distance = |c: &CornerDescriptor, all: &[CornerDescriptor]| {
                let d = all.iter().map(|o| (o.x - c.x).hypot(o.y - c.y));
                d.fold(f32::INFINITY, f32::min)
            };
            let base = DetectorConfig::balanced()
                .with_threshold(30.0)
                .without_orientation();
            let plain = base.without_refiner();
            let full = detect(plain, SearchScale::Full);
            let half = detect(plain, SearchScale::Half);
            assert!(half.iter().all(|c| distance(c, &full) < 1e-3), "{name}");

            let refined = base.with_refiner(SaddlePoint::new(2));
            let full = detect(refined, SearchScale::Full);
            let refined_half = detect(refined, SearchScale::Half);
            assert!(
                refined_half.iter().all(|c| distance(c, &full) == 0.0),
                "{name}"
            );
            for c in &full {
                if distance(c, &half) < 1.0 {
                    assert!(distance(c, &refined_half) < 1.0, "{name}: {c:?}");
                }
            }
        }
    }
}
