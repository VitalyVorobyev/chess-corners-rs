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
//! The dense detector may run on an upscaled copy of the input
//! ([`FrameImages`]). Its peaks are mapped to the input before the image
//! refiner runs, so everything after the peaks — image refinement, merging,
//! the noise estimate, the covariance — is in input pixels; only the
//! orientation fit samples the upscaled copy again.
//!
//! The generic driver [`detect_multiscale`] is parameterised over
//! [`DenseDetector`], so both the ChESS and Radon detectors flow
//! through the same orchestrator. The dispatch behind
//! [`crate::Detector::detect_u8`] selects the detector ZST per
//! [`crate::DetectionStrategy`]. End users should reach detection
//! through [`crate::Detector`].
#![allow(deprecated)]

use crate::diagnostics::{DetectionReport, SearchReport, SearchedResponse};
use crate::{
    DetectionStrategy, DetectorConfig, ImageRefiner, NoiseLevel, OnRefinerReject, Uncertainty,
};
use box_image_pyramid::{build_pyramid, PyramidBuffers, PyramidParams};
use chess_corners_core::{describe_corners, estimate_noise_sigma_u8, merge_corners_simple, Corner};
use chess_corners_core::{
    CenterOfMassConfig, CenterOfMassRefiner, CornerRefiner, FrameMap, ImageView, OrientationMethod,
    RadonBuffers, RadonDetector, Refiner, RefinerKind, Roi,
};
use chess_corners_core::{ChessBuffers, ChessDetector, CornerDescriptor, DenseDetector};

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
/// the dense detector and the orientation fit read — the input itself, or a
/// copy of it upscaled `upscale` times.
#[derive(Clone, Copy)]
pub(crate) struct FrameImages<'a> {
    input: ImageView<'a>,
    detection: ImageView<'a>,
    upscale: u32,
}

impl<'a> FrameImages<'a> {
    /// Detect on the input itself.
    pub(crate) fn unscaled(input: ImageView<'a>) -> Self {
        Self {
            input,
            detection: input,
            upscale: 1,
        }
    }

    /// Detect on `detection`, the input upscaled `upscale` times.
    pub(crate) fn upscaled(input: ImageView<'a>, detection: ImageView<'a>, upscale: u32) -> Self {
        Self {
            input,
            detection,
            upscale,
        }
    }

    /// The map between the input (coarse) and the detection image (fine).
    fn map(&self) -> FrameMap {
        FrameMap::new(self.upscale as f32)
    }
}

/// The refiners that give detected peaks their final position: `refiner`,
/// and the `fallback` that localizes the peaks `refiner` rejects or does not
/// converge on (ChESS's center of mass under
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

    /// Select whether both refiners report a position covariance.
    fn with_covariance(self, report: bool) -> Self {
        Self {
            refiner: self.refiner.with_covariance(report),
            fallback: self.fallback.map(|f| f.with_covariance(report)),
        }
    }
}

/// Patch half-width of the final refiner, or `0` when none runs: the
/// extra ROI margin a refined corner needs.
fn refiner_radius(refiner: Option<&FinalRefiner>) -> i32 {
    refiner.map_or(0, FinalRefiner::radius)
}

/// Give the peaks of `response` their final position, in the input frame,
/// with `refiner` when one runs. `origin` is the pixel of the detection image
/// the response starts at.
fn localize<D: DenseDetector>(
    detector: &D,
    peaks: Vec<Corner>,
    response: &D::Response<'_>,
    images: &FrameImages<'_>,
    origin: [i32; 2],
    refiner: Option<&mut FinalRefiner>,
) -> Vec<Corner> {
    let frame = images.map().with_origin(origin);
    match refiner {
        Some(FinalRefiner { refiner, fallback }) => detector.localize_peaks(
            peaks,
            response,
            images.input,
            frame,
            refiner,
            fallback.as_mut().map(|f| f as &mut dyn CornerRefiner),
        ),
        None => {
            let mut corners = peaks;
            for c in &mut corners {
                [c.x, c.y] = frame.to_coarse([c.x, c.y]);
            }
            corners
        }
    }
}

// ---------------------------------------------------------------------------
// Descriptors and position covariance
// ---------------------------------------------------------------------------

/// One frame's detection result.
#[derive(Debug, Default)]
pub(crate) struct Frame {
    pub(crate) corners: Vec<CornerDescriptor>,
    /// The image noise σ, in gray levels, the corners' position covariances
    /// were computed with: `None` when no corner carries one
    /// (`Uncertainty::Off`, or no localizer reported one) or the estimate
    /// declined.
    pub(crate) noise_sigma: Option<f32>,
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
const MIN_SEARCH: f32 = 2.5;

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
/// and detection around the seeds. The owned [`Refiner`] (if any) and
/// `buffers` are reused across every ROI, matching the "no per-corner
/// allocation" contract; under `rayon` the ROIs run in parallel jobs, each
/// with buffers and a refiner of its own.
struct FrameStages<'a, D: DenseDetector> {
    pass: DetectionPass<'a, D>,
    buffers: &'a mut D::Buffers,
    refiner: Option<FinalRefiner>,
    shape: &'a DetectorShape,
    /// Where the stages count what they drop, when someone asked.
    report: Option<&'a mut DetectionReport>,
}

/// What every detection on one frame shares: everything but the scratch, so
/// one value serves every ROI and every worker.
struct DetectionPass<'a, D: DenseDetector> {
    detector: &'a D,
    params: &'a D::Params,
    images: FrameImages<'a>,
    /// Extra margin the refiners need around a peak.
    refine_border: i32,
    /// Count what the stages drop.
    counts: bool,
}

/// The corners of one search, and its counts when the pass keeps them.
type Found = (Vec<Corner>, Option<SearchReport>);

impl<D: DenseDetector> DetectionPass<'_, D> {
    /// The peaks of `response`.
    fn peaks(&self, response: &D::Response<'_>, refine_border: i32) -> Found {
        let (detector, params) = (self.detector, self.params);
        if !self.counts {
            let peaks = detector.detect_corners(response, params, refine_border);
            return (peaks, None);
        }
        let (peaks, rejects) =
            detector.detect_corners_with_rejects(response, params, refine_border);
        let strongest = detector.strongest_response(response);
        let threshold = detector.acceptance_threshold(params, strongest);
        let report = SearchReport::of_peaks(strongest, threshold, peaks.len(), rejects);
        (peaks, Some(report))
    }

    /// Corners of the whole detection image: response → peaks →
    /// localization. Positions are in the input frame.
    fn full(&self, buffers: &mut D::Buffers, refiner: Option<&mut FinalRefiner>) -> Found {
        let (detector, params) = (self.detector, self.params);
        let resp = detector.compute_response(self.images.detection, params, buffers);
        let (peaks, report) = self.peaks(&resp, self.refine_border);
        let corners = localize(detector, peaks, &resp, &self.images, [0, 0], refiner);
        (corners, report)
    }

    /// Corners of the tile `roi` of the detection image whose detected peak
    /// lies in `keep`: response → peaks → localization. Positions are in the
    /// input frame.
    fn tile(
        &self,
        buffers: &mut D::Buffers,
        refiner: Option<&mut FinalRefiner>,
        roi: RoiBounds,
        keep: RoiBounds,
    ) -> Found {
        let (detector, params) = (self.detector, self.params);
        let origin = [roi.0, roi.1];
        let resp = detector.compute_response_patch(self.images.detection, roi, params, buffers);
        let (mut peaks, report) = self.peaks(&resp, self.refine_border);
        peaks.retain(|c| {
            let [x, y] = [c.x + origin[0] as f32, c.y + origin[1] as f32];
            x >= keep.0 as f32 && x < keep.2 as f32 && y >= keep.1 as f32 && y < keep.3 as f32
        });
        let corners = localize(detector, peaks, &resp, &self.images, origin, refiner);
        (corners, report)
    }
}

impl<'a, D> FrameStages<'a, D>
where
    D: DenseDetector + Sync,
    D::Params: Sync,
{
    fn new(
        images: FrameImages<'a>,
        detector: &'a D,
        params: &'a D::Params,
        buffers: &'a mut D::Buffers,
        shape: &'a DetectorShape,
        report: Option<&'a mut DetectionReport>,
    ) -> Self {
        // The refiner widens the margins only when one runs, so the
        // peak-fit-only Radon path keeps its full area near the border.
        let refiner = shape.refiner();
        Self {
            pass: DetectionPass {
                detector,
                params,
                images,
                refine_border: refiner_radius(refiner.as_ref()),
                counts: report.is_some(),
            },
            buffers,
            refiner,
            shape,
            report,
        }
    }

    /// Margin inside an ROI's border where no peak is found.
    fn roi_border(&self) -> i32 {
        self.pass.detector.roi_border(self.pass.params) + self.pass.refine_border
    }

    /// Corners of the whole detection image.
    fn detect(&mut self) -> Vec<Corner> {
        let (corners, search) = self.pass.full(self.buffers, self.refiner.as_mut());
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
            let frame = self.shape.response_frame(&self.pass.images, image, scale);
            report.search = search.on_image(&frame).finding(corners);
        }
    }

    /// The corners of the pyramid level `level`, in its own frame, placed by
    /// the detector's own localizer. They only place ROIs, which find and
    /// localize the corners themselves, so the image refiner does not run: a
    /// peak it rejected here would lose the corner.
    /// `scale` is the level's size relative to the detection image.
    fn seeds(&mut self, level: ImageView<'_>, scale: f32) -> Vec<Corner> {
        let (detector, params) = (self.pass.detector, self.pass.params);
        let resp = detector.compute_response(level, params, self.buffers);
        let (peaks, search) = self.pass.peaks(&resp, 0);
        let seeds = match self.shape.own_refiner() {
            Some(mut own) => {
                detector.localize_peaks(peaks, &resp, level, FrameMap::IDENTITY, &mut own, None)
            }
            None => peaks,
        };
        drop(resp);
        self.report_search(search, &seeds, level, scale);
        seeds
    }

    /// Corners of the ROI `roi` of the detection image, detected on a tile
    /// that extends past it by the detection margin: `roi` keeps every
    /// corner the whole image has there.
    fn detect_in(&mut self, roi: RoiBounds) -> Vec<Corner> {
        let border = self.roi_border();
        let image = self.pass.images.detection;
        let tile = (
            (roi.0 - border).max(0),
            (roi.1 - border).max(0),
            (roi.2 + border).min(image.width() as i32),
            (roi.3 + border).min(image.height() as i32),
        );
        let refiner = self.refiner.as_mut();
        self.pass.tile(self.buffers, refiner, tile, roi).0
    }

    /// Corners of every tile of `rois`, in ROI order, that the frame's
    /// acceptance test keeps.
    fn detect_rois(&mut self, rois: &[RoiBounds]) -> Vec<Corner> {
        let pass = &self.pass;
        // Each ROI's corners depend only on its pixels, so a parallel job
        // with fresh buffers and refiner returns what the frame's own would;
        // `collect` keeps seed order.
        #[cfg(feature = "rayon")]
        let per_roi: Vec<Found> = {
            use rayon::prelude::*;
            let shape = self.shape;
            rois.par_iter()
                .map_init(
                    || (D::Buffers::default(), shape.refiner()),
                    |(buffers, refiner), &roi| pass.tile(buffers, refiner.as_mut(), roi, roi),
                )
                .collect()
        };
        #[cfg(not(feature = "rayon"))]
        let per_roi = {
            let (buffers, refiner) = (&mut *self.buffers, &mut self.refiner);
            rois.iter()
                .map(|&roi| pass.tile(buffers, refiner.as_mut(), roi, roi))
        };
        let mut corners = Vec::new();
        let mut windows: Option<SearchReport> = None;
        for (found, counts) in per_roi {
            corners.extend(found);
            if let Some(counts) = counts {
                windows = Some(windows.unwrap_or_default().plus(counts));
            }
        }

        // Each ROI judged its peaks against itself; apply the frame-level
        // acceptance test to the union (see [`DenseDetector::retain_frame_peaks`]).
        let (detector, params) = (pass.detector, pass.params);
        let windows = windows.map(|w| {
            let strengths = corners.iter().map(|c| c.strength);
            let strongest = strengths.reduce(f32::max).unwrap_or(w.strongest_response);
            let threshold = detector.acceptance_threshold(params, strongest);
            (w.finding(&corners), threshold)
        });
        detector.retain_frame_peaks(&mut corners, params);
        if let (Some(report), Some((windows, threshold))) = (&mut self.report, windows) {
            let frame = self
                .shape
                .response_frame(&pass.images, pass.images.detection, 1.0);
            report.window_search = Some(windows.on_image(&frame).accepting(threshold, &corners));
        }
        corners
    }

    /// Merge `corners` (input frame) and lift them into the frame's
    /// descriptors.
    fn finish(self, mut corners: Vec<Corner>) -> Frame {
        let shape = self.shape;
        let images = &self.pass.images;
        let found = corners.len();
        let mut merged = merge_corners_simple(&mut corners, shape.merge_radius);
        if let Some(report) = self.report {
            report.merged_duplicates = found - merged.len();
            report.corners = merged.len();
        }
        // The detector's own peak-fit covariance (Radon) for the corners the
        // image refiner left at their peak. Like every noise covariance it
        // holds only for the pixels the caller supplied: interpolation
        // correlates the noise of an upscaled image.
        if shape.uncertainty.propagates() && images.upscale == 1 {
            let (detector, params) = (self.pass.detector, self.pass.params);
            detector.attach_peak_covariance(&mut merged, images.input, params, self.buffers);
        }
        shape.describe(images, merged)
    }
}

// ---------------------------------------------------------------------------
// Generic multiscale orchestrator (driven by DenseDetector)
// ---------------------------------------------------------------------------

/// The core image refiner `refiner` selects: the one place the facade lowers
/// [`DetectorConfig::refiner`].
fn core_image_refiner(refiner: Option<ImageRefiner>) -> Option<RefinerKind> {
    refiner.map(|refiner| match refiner {
        ImageRefiner::SaddlePoint(cfg) => RefinerKind::SaddlePoint(cfg),
    })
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

/// Pixel-shape arguments common to every detector path (descriptor
/// sampling + orientation + post-detection merge). Lets the generic
/// orchestrator stay parameter-symmetric over [`DenseDetector`].
struct DetectorShape {
    /// ChESS's own localizer, the center of mass of its response map. `None`
    /// for Radon, whose peaks come placed by its peak fit.
    center_of_mass: Option<CenterOfMassConfig>,
    /// The image refiner that gives the peaks their final position instead.
    image_refiner: Option<RefinerKind>,
    /// What happens to a ChESS peak the image refiner rejects.
    on_refiner_reject: OnRefinerReject,
    descriptor_ring_radius: u32,
    orientation_method: Option<OrientationMethod>,
    uncertainty: Uncertainty,
    /// Merge radius, in input-image pixels.
    merge_radius: f32,
    /// Response samples per pixel of the searched image, along each axis.
    response_upsample: usize,
}

impl DetectorShape {
    /// The frame of the response to `image`, which is the detection image of
    /// `images` sampled at `scale`.
    fn response_frame(
        &self,
        images: &FrameImages<'_>,
        image: ImageView<'_>,
        scale: f32,
    ) -> ResponseFrame {
        let image_scale = images.upscale as f32 * scale;
        ResponseFrame {
            size: [image.width(), image.height()].map(|v| v * self.response_upsample),
            // The Radon upsampling keeps sample 0 on pixel 0; the other two
            // scale about the image corner.
            scale: image_scale * self.response_upsample as f32,
            origin: FrameMap::new(image_scale).to_coarse([0.0, 0.0])[0],
        }
    }

    /// The detector's own localizer, when it runs apart from the peak
    /// detection.
    fn own_refiner(&self) -> Option<Refiner> {
        self.center_of_mass
            .map(|cfg| Refiner::CenterOfMass(CenterOfMassRefiner::new(cfg)))
    }

    /// The refiner that gives the detected peaks their final position: the
    /// image refiner when one is set, else the detector's own. `None` keeps
    /// the peaks as detected. It reports a covariance when the frame's
    /// uncertainty propagates one.
    fn refiner(&self) -> Option<FinalRefiner> {
        let refiners = match &self.image_refiner {
            None => FinalRefiner {
                refiner: self.own_refiner()?,
                fallback: None,
            },
            Some(kind) => FinalRefiner {
                refiner: Refiner::from_kind(kind.clone()),
                fallback: match self.on_refiner_reject {
                    OnRefinerReject::Drop => None,
                    OnRefinerReject::KeepCenterOfMass => self.own_refiner(),
                },
            },
        };
        Some(refiners.with_covariance(self.uncertainty.propagates()))
    }

    /// Lift merged corners into descriptors, and attach each corner's
    /// position covariance in px² when the noise level is available. The
    /// orientation is fitted on the detection image, whose ring support the
    /// corner was detected with (per [`describe_corners`]); positions and
    /// the noise level are those of the input.
    fn describe(&self, images: &FrameImages<'_>, corners: Vec<Corner>) -> Frame {
        let has_covariance = corners
            .iter()
            .any(|c| c.noise_covariance_per_unit_variance().is_some());
        let sigma = match self.uncertainty {
            _ if !has_covariance => None,
            Uncertainty::Off => None,
            Uncertainty::Propagated { noise } => match noise {
                NoiseLevel::Known(sigma) => Some(sigma),
                NoiseLevel::Estimate => {
                    let input = images.input;
                    estimate_noise_sigma_u8(input.data(), input.width(), input.height())
                }
            },
        };
        // `describe_corners` keeps one descriptor per corner, in order.
        let covariances: Option<Vec<_>> =
            sigma.map(|s| corners.iter().map(|c| c.position_covariance(s)).collect());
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
            self.descriptor_ring_radius,
            on_detection,
            self.orientation_method,
        );
        for (d, xy) in descriptors.iter_mut().zip(positions) {
            [d.x, d.y] = xy;
        }
        if let Some(covariances) = covariances {
            for (d, cov) in descriptors.iter_mut().zip(covariances) {
                d.position_covariance = cov;
            }
        }
        Frame {
            corners: descriptors,
            noise_sigma: sigma,
        }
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

/// Generic multiscale corner detection driver.
///
/// Runs a single-scale detection when `run.multiscale` is `None` or the
/// pyramid has no level below the detection image (one level requested, or
/// the image too small to halve); otherwise finds seeds on the coarsest
/// level and detects inside a base-image ROI around each before merging
/// duplicates and producing descriptors.
///
/// The detector is selected through the [`DenseDetector`] trait, so
/// both ChESS and Radon share the same control flow. Peak extraction
/// stays inside [`DenseDetector::detect_corners`] (integer ChESS peaks,
/// Radon peaks placed by its 3-point peak fit); the final refiner
/// (ChESS's center of mass or an image refiner) runs as a separate
/// post-detection stage via [`DenseDetector::localize_peaks`].
///
/// `descriptor_ring_radius` and `orientation_method` are sourced from
/// the ChESS-derived params even when the active detector is Radon —
/// descriptor sampling and orientation are detector-agnostic stages
/// downstream of peak extraction.
fn detect_multiscale<D>(
    run: MultiscaleRun<'_>,
    images: FrameImages<'_>,
    detector: &D,
    params: &D::Params,
    detector_buffers: &mut D::Buffers,
    shape: &DetectorShape,
) -> Frame
where
    D: DenseDetector + Sync,
    D::Params: Sync,
{
    let MultiscaleRun {
        pyramid_buffers,
        multiscale,
        report,
    } = run;
    let multiscale = multiscale.as_ref();
    let base = images.detection;
    let mut stages = FrameStages::new(images, detector, params, detector_buffers, shape, report);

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
        return Frame::default();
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
        merge_radius = shape.merge_radius,
        candidates = corners.len()
    )
    .entered();
    stages.finish(corners)
}

// ---------------------------------------------------------------------------
// Detector-typed entry points (called by the facade Detector dispatch)
// ---------------------------------------------------------------------------

/// A detection pipeline that runs over whichever [`DenseDetector`] the
/// active [`DetectionStrategy`] selects. Implemented once per entry
/// point (full-frame multiscale, single-scale ROI); the strategy →
/// detector/params/[`DetectorShape`] lowering lives solely in
/// [`dispatch_strategy`], so the two entry points cannot drift on how a
/// strategy is configured.
trait StrategyPipeline {
    type Output;

    fn run<D>(
        self,
        images: FrameImages<'_>,
        detector: &D,
        params: &D::Params,
        buffers: &mut D::Buffers,
        shape: &DetectorShape,
    ) -> Self::Output
    where
        D: DenseDetector + Sync,
        D::Params: Sync;
}

/// Lower `cfg.strategy` into the concrete detector marker, its params,
/// its scratch buffers, and the shared post-detection [`DetectorShape`],
/// then hand them to `pipeline`. This is the single place the
/// ChESS/Radon per-strategy configuration is assembled; entry points
/// supply only the pipeline body.
fn dispatch_strategy<P: StrategyPipeline>(
    images: FrameImages<'_>,
    cfg: &DetectorConfig,
    chess_buffers: &mut ChessBuffers,
    radon_buffers: &mut RadonBuffers,
    pipeline: P,
) -> P::Output {
    let image_refiner = core_image_refiner(cfg.refiner);
    match &cfg.strategy {
        DetectionStrategy::Chess(chess) => {
            let chess_params = cfg.chess_params();
            let shape = DetectorShape {
                center_of_mass: Some(chess_params.center_of_mass),
                image_refiner,
                on_refiner_reject: chess.on_refiner_reject,
                descriptor_ring_radius: chess_params.ring_radius(),
                orientation_method: chess_params.orientation_method,
                uncertainty: cfg.uncertainty,
                merge_radius: cfg.merge_radius,
                response_upsample: 1,
            };
            pipeline.run(images, &ChessDetector, &chess_params, chess_buffers, &shape)
        }
        DetectionStrategy::Radon(_) => {
            let radon_params = cfg.radon_detector_params();
            let shape = DetectorShape {
                center_of_mass: None,
                image_refiner,
                // Radon never drops a peak.
                on_refiner_reject: OnRefinerReject::Drop,
                // Radon strategies don't carry a descriptor-ring knob;
                // descriptors sample the canonical r=5 ring downstream.
                // Orientation method is top-level on DetectorConfig.
                descriptor_ring_radius: chess_corners_core::ChessParams::default().ring_radius(),
                orientation_method: cfg.orientation_method,
                uncertainty: cfg.uncertainty,
                merge_radius: cfg.merge_radius,
                response_upsample: radon_params.image_upsample.clamp(1, 2) as usize,
            };
            pipeline.run(images, &RadonDetector, &radon_params, radon_buffers, &shape)
        }
    }
}

/// [`StrategyPipeline`] for the full-frame coarse-to-fine detector.
struct MultiscaleRun<'a> {
    pyramid_buffers: &'a mut PyramidBuffers,
    multiscale: Option<CoarseToFineParams>,
    report: Option<&'a mut DetectionReport>,
}

impl StrategyPipeline for MultiscaleRun<'_> {
    type Output = Frame;

    fn run<D>(
        self,
        images: FrameImages<'_>,
        detector: &D,
        params: &D::Params,
        buffers: &mut D::Buffers,
        shape: &DetectorShape,
    ) -> Frame
    where
        D: DenseDetector + Sync,
        D::Params: Sync,
    {
        detect_multiscale(self, images, detector, params, buffers, shape)
    }
}

/// [`StrategyPipeline`] for the response map a detection searches as a
/// whole: that of the smallest pyramid level, or of the detection image when
/// there is no pyramid.
struct ResponseMapRun<'a> {
    pyramid_buffers: &'a mut PyramidBuffers,
    multiscale: Option<CoarseToFineParams>,
}

impl StrategyPipeline for ResponseMapRun<'_> {
    type Output = SearchedResponse;

    fn run<D>(
        self,
        images: FrameImages<'_>,
        detector: &D,
        params: &D::Params,
        buffers: &mut D::Buffers,
        shape: &DetectorShape,
    ) -> SearchedResponse
    where
        D: DenseDetector + Sync,
        D::Params: Sync,
    {
        let base = images.detection;
        let level = coarsest_level(base, self.multiscale.as_ref(), self.pyramid_buffers);
        let (image, scale) = level.unwrap_or((base, 1.0));
        let map = detector.response_map(&detector.compute_response(image, params, buffers));
        SearchedResponse::new(map, &shape.response_frame(&images, image, scale))
    }
}

/// [`StrategyPipeline`] for the single-scale ROI detector.
struct RoiRun {
    roi: Roi,
}

impl StrategyPipeline for RoiRun {
    type Output = Frame;

    fn run<D>(
        self,
        images: FrameImages<'_>,
        detector: &D,
        params: &D::Params,
        buffers: &mut D::Buffers,
        shape: &DetectorShape,
    ) -> Frame
    where
        D: DenseDetector + Sync,
        D::Params: Sync,
    {
        detect_roi_generic(images, self.roi, detector, params, buffers, shape)
    }
}

/// Detect corners through the generic orchestrator. The `cfg.strategy`
/// selects between [`ChessDetector`] and [`RadonDetector`]; both
/// flow through the same control flow. `report` receives what each stage
/// dropped.
pub(crate) fn detect_with_buffers(
    images: FrameImages<'_>,
    cfg: &DetectorConfig,
    pyramid_buffers: &mut PyramidBuffers,
    chess_buffers: &mut ChessBuffers,
    radon_buffers: &mut RadonBuffers,
    report: Option<&mut DetectionReport>,
) -> Frame {
    let multiscale = cfg.coarse_to_fine_params();
    dispatch_strategy(
        images,
        cfg,
        chess_buffers,
        radon_buffers,
        MultiscaleRun {
            pyramid_buffers,
            multiscale,
            report,
        },
    )
}

/// The response map [`detect_with_buffers`] searches as a whole.
pub(crate) fn searched_response(images: FrameImages<'_>, cfg: &DetectorConfig) -> SearchedResponse {
    dispatch_strategy(
        images,
        cfg,
        &mut ChessBuffers::default(),
        &mut RadonBuffers::default(),
        ResponseMapRun {
            pyramid_buffers: &mut PyramidBuffers::default(),
            multiscale: cfg.coarse_to_fine_params(),
        },
    )
}

/// Detect corners inside `roi` of `base` at full resolution. The
/// `cfg.strategy` selects between [`ChessDetector`] and [`RadonDetector`];
/// both flow through [`detect_roi_generic`]. This is single-scale local
/// detection: the config's multiscale/upscale sections do not participate.
pub(crate) fn detect_roi_with_buffers(
    base: ImageView<'_>,
    roi: Roi,
    cfg: &DetectorConfig,
    chess_buffers: &mut ChessBuffers,
    radon_buffers: &mut RadonBuffers,
) -> Frame {
    dispatch_strategy(
        FrameImages::unscaled(base),
        cfg,
        chess_buffers,
        radon_buffers,
        RoiRun { roi },
    )
}

/// Single-scale ROI corner detection.
///
/// Detects on a tile that extends past the ROI by the detection margin (see
/// [`FrameStages::detect_in`]), keeps the corners whose detected peak lies
/// inside `roi`, clamped to the image, and produces descriptors through the
/// shared merge + describe stage. The noise level is estimated over the
/// whole image, so covariances match a full-frame run.
///
/// A fully out-of-range or degenerate post-clamp ROI yields no corners.
fn detect_roi_generic<D>(
    images: FrameImages<'_>,
    roi: Roi,
    detector: &D,
    params: &D::Params,
    detector_buffers: &mut D::Buffers,
    shape: &DetectorShape,
) -> Frame
where
    D: DenseDetector + Sync,
    D::Params: Sync,
{
    // The clamp comes before the cast: a bound may exceed `i32::MAX`.
    let base = images.detection;
    let clamp_x = |x: usize| x.min(base.width()) as i32;
    let clamp_y = |y: usize| y.min(base.height()) as i32;
    let (x0, x1) = (clamp_x(roi.x0()), clamp_x(roi.x1()));
    let (y0, y1) = (clamp_y(roi.y0()), clamp_y(roi.y1()));
    if x1 <= x0 || y1 <= y0 {
        return Frame::default();
    }

    let mut stages = FrameStages::new(images, detector, params, detector_buffers, shape, None);
    let corners = stages.detect_in((x0, y0, x1, y1));
    stages.finish(corners)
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
        let mut radon_buffers = RadonBuffers::default();
        let corners = detect_with_buffers(
            FrameImages::unscaled(view),
            &cfg,
            &mut pyramid,
            &mut chess_buffers,
            &mut radon_buffers,
            None,
        );
        assert!(corners.corners.is_empty());
        assert_eq!(corners.noise_sigma, None);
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
