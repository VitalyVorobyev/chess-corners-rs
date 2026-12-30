//! Two-stage dense corner detector abstraction.
//!
//! [`DenseDetector`] is the contract the multiscale orchestrator drives
//! over: each implementor computes a dense per-pixel response over an
//! [`ImageView`] (stage 1) and extracts subpixel corner peaks from it
//! (stage 2); [`DenseDetector::localize_peaks`] then gives the
//! peaks their final position: the ChESS center-of-mass localizer, or an
//! image refiner on either detector.
//!
//! Two zero-sized implementors live alongside the trait:
//!
//! - [`ChessDetector`] — wraps the ChESS response kernel
//!   ([`crate::chess_response_u8`]) and the
//!   threshold + NMS + cluster-filter stage
//!   ([`crate::detect_peaks_from_response_with_refine_radius`]).
//! - [`RadonDetector`] — wraps the whole-image Duda-Frese Radon
//!   response ([`crate::radon_response_u8`]) and the
//!   threshold + NMS + 3-point Gaussian peak-fit stage
//!   ([`crate::detect_peaks_from_radon`]), which is its subpixel
//!   localizer; image refinement keeps the peak-fit position unless the
//!   refiner converges.
//!
//! The free functions named above remain public; the trait is an
//! additive uniform interface, not a replacement.
//!
//! # Toolchain note
//!
//! [`DenseDetector::Response`] is a generic associated type (GAT);
//! downstream consumers need Rust 1.65 or newer. This workspace
//! already pins nightly via `rust-toolchain.toml`, so the trait is
//! always available here.

use super::{
    chess::{
        detect::{
            detect_peaks_from_response_with_refine_radius, refine_corners, response_floor,
            search_peaks as search_chess_peaks,
        },
        response::{chess_response_u8_into, chess_response_u8_patch_into, Roi},
    },
    radon::{
        detect::{
            attach_peak_fit_covariances, relative_floor, retain_above_relative_threshold,
            search_peaks as search_radon_peaks,
        },
        detect_peaks_from_radon, radon_response_u8, RadonBuffers, RadonDetectorParams,
        RadonResponseView,
    },
    Corner, PeakRejects,
};
use crate::frame::FrameMap;
use crate::imageview::ImageView;
use crate::refine::{refine_each, CornerRefiner, RefineContext, RefineStatus};
use crate::{ChessParams, ResponseMap};

/// Sealing supertrait for [`DenseDetector`]. Implemented only for the
/// in-crate detector markers, so downstream crates cannot add their own
/// [`DenseDetector`] implementations.
mod private {
    pub trait Sealed {}
}

/// Two-stage dense corner detector contract.
///
/// Implementors compute a dense per-pixel response over the input
/// image (`compute_response`, stage 1) and extract subpixel corner
/// peaks from it (`detect_corners`, stage 2). The two stages share
/// reusable scratch through [`Self::Buffers`] so a multiscale
/// orchestrator can amortise allocations across frames.
///
/// Each detector has its own subpixel localizer on its response map:
/// ChESS's center of mass runs through [`Self::localize_peaks`];
/// Radon's peak fit runs inside [`Self::detect_corners`]. An optional
/// image refiner (see [`RefinerKind`](crate::RefinerKind)) also runs
/// through [`Self::localize_peaks`], in place of ChESS's center of
/// mass and on top of Radon's peak fit.
///
/// # Toolchain
///
/// Uses generic associated types ([`Self::Response`]); downstream
/// consumers require Rust 1.65 or newer.
///
/// # Stability
///
/// This trait is **sealed** via a private supertrait bound and cannot
/// be implemented outside this crate. The only implementors are
/// [`ChessDetector`] and [`RadonDetector`]; it is not a public
/// extension point, so its method set may evolve without a breaking
/// release.
pub trait DenseDetector: private::Sealed {
    /// Detector-specific tuning parameters.
    type Params;
    /// Reusable scratch buffers. Allocated once via
    /// [`Default::default`] and reused across `compute_response`
    /// calls to avoid per-frame allocation.
    type Buffers: Default;
    /// Native response representation. May be owned (a borrow of an
    /// owned [`ResponseMap`] in [`Self::Buffers`]) or a transient
    /// view ([`RadonResponseView`]) over the same scratch. The
    /// borrow lifetime ties the response back to the buffers that
    /// produced it.
    type Response<'a>
    where
        Self: 'a,
        Self::Buffers: 'a;

    /// Compute the dense response over `view`, writing into
    /// `buffers` and returning a borrowed handle.
    fn compute_response<'a>(
        &self,
        view: ImageView<'_>,
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a>;

    /// Extract corner peaks from `response`. Positions are in the
    /// input-image frame (the same frame `view` was passed in at
    /// [`Self::compute_response`]).
    ///
    /// `refine_border` is an *additional* base-image-pixel margin
    /// the implementor must keep around each accepted peak so that a
    /// downstream image-domain refiner with that patch half-width
    /// has full support. Passing `0` selects "no extra refiner
    /// margin" — appropriate when refinement happens through a
    /// separate stage that does its own bounds check. Whether the
    /// implementor extends its own border (ChESS) or ignores the
    /// argument (Radon — its NMS + Gaussian peak-fit already enforce
    /// the support needed) is detector-specific.
    fn detect_corners(
        &self,
        response: &Self::Response<'_>,
        params: &Self::Params,
        refine_border: i32,
    ) -> Vec<Corner>;

    /// [`Self::detect_corners`] with the number of candidates it dropped. The
    /// corners are the same.
    fn detect_corners_with_rejects(
        &self,
        response: &Self::Response<'_>,
        params: &Self::Params,
        refine_border: i32,
    ) -> (Vec<Corner>, PeakRejects);

    /// The response a peak must exceed in a frame whose strongest response is
    /// `strongest`: fixed for ChESS, a fraction of `strongest` for Radon.
    fn acceptance_threshold(&self, params: &Self::Params, strongest: f32) -> f32;

    /// An owned copy of `response`.
    fn response_map(&self, response: &Self::Response<'_>) -> ResponseMap;

    /// The strongest value of `response`, `0` when it is empty.
    fn strongest_response(&self, response: &Self::Response<'_>) -> f32;

    /// Compute the dense response over the sub-rectangle
    /// `[x0..x1) × [y0..y1)` of `base`, where the ROI is given as the
    /// tuple `(x0, y0, x1, y1)`. The returned response is sized to
    /// the ROI; any [`Corner`] positions produced from it by
    /// [`Self::detect_corners`] are **patch-local** (origin = ROI's
    /// top-left), and the caller is responsible for shifting them
    /// back into base-image coordinates by adding `(x0, y0)`.
    ///
    /// Implementors may reach outside the ROI to compute responses
    /// near its borders (so that an ROI tile produces values
    /// numerically identical to the full-frame response on the
    /// overlapping interior). The shared `buffers` is reused across
    /// calls.
    fn compute_response_patch<'a>(
        &self,
        base: ImageView<'_>,
        roi: (i32, i32, i32, i32),
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a>;

    /// Apply the frame-level acceptance test to the union of the peaks
    /// [`Self::detect_corners`] returned for every ROI patch of one
    /// frame (see [`Self::compute_response_patch`]).
    ///
    /// A patch can only judge a peak against itself. A detector whose
    /// threshold is relative to the frame's strongest response (Radon)
    /// therefore admits, inside a patch without a strong corner, peaks
    /// far below the frame threshold; this pass re-applies the threshold
    /// against the strongest peak of the union — the frame's strongest
    /// response wherever the coarse level seeded it. A per-patch threshold
    /// is never stricter than that, so the result is the set of peaks the
    /// detector accepts against that maximum.
    ///
    /// The default keeps every corner: an absolute threshold (ChESS)
    /// already decided each peak inside its patch.
    fn retain_frame_peaks(&self, corners: &mut Vec<Corner>, params: &Self::Params) {
        let _ = (corners, params);
    }

    /// Margin (in **base-image pixels**) inside the border of an ROI where
    /// [`Self::compute_response_patch`] + [`Self::detect_corners`] return no
    /// peak: an ROI must reach this far past the area it is meant to search,
    /// except where it ends at the image border.
    ///
    /// ChESS computes the response of every ROI pixel from the full image,
    /// so this is the NMS radius. Radon sees the ROI's pixels only, which
    /// adds its ray support and the pixel of its peak fit.
    fn roi_border(&self, params: &Self::Params) -> i32;

    /// Give `peaks`, as [`Self::detect_corners`] returned them for
    /// `response`, their final position with `refiner`, in the frame of
    /// `image`.
    ///
    /// `frame` places the response (the fine frame) relative to `image` (the
    /// coarse frame), so the peaks may come from an upscaled copy of `image`
    /// or from a tile of it: they are mapped to `image` first, an image
    /// refiner fits `image`'s own pixels, and the center of mass reads the
    /// response where it is.
    ///
    /// ChESS peaks sit on integer pixels, so ChESS drops the ones `refiner`
    /// does not accept. With a `fallback`, a peak `refiner` rejects or does
    /// not converge on takes `fallback`'s result instead, as in
    /// [`crate::refine_corners_on_image_with_fallback`]; the facade passes
    /// the center-of-mass localizer, so an image refiner then never costs a
    /// corner the center of mass would have kept.
    ///
    /// Radon peaks are already subpixel (the peak fit). Its
    /// [`RadonResponseView`] is not a [`ResponseMap`], so the refiner sees
    /// only the image and starts from the peak fit. A corner keeps its
    /// peak-fit position (and covariance) unless the refiner converges on it
    /// — the saddle-point refiner does so when its re-centred fit converged —
    /// and is never dropped, so `fallback` is not used. The center-of-mass
    /// refiner, which reads the response map, converges on no Radon peak.
    fn localize_peaks(
        &self,
        peaks: Vec<Corner>,
        response: &Self::Response<'_>,
        image: ImageView<'_>,
        frame: FrameMap,
        refiner: &mut dyn CornerRefiner,
        fallback: Option<&mut dyn CornerRefiner>,
    ) -> Vec<Corner>;

    /// [`Self::localize_peaks`] for a response computed on `image` itself,
    /// without a fallback.
    fn refine_peaks_on_image(
        &self,
        corners: Vec<Corner>,
        image: ImageView<'_>,
        response: &Self::Response<'_>,
        refiner: &mut dyn CornerRefiner,
    ) -> Vec<Corner> {
        self.localize_peaks(corners, response, image, FrameMap::IDENTITY, refiner, None)
    }

    /// [`Self::localize_peaks`] for a response computed on `image` itself,
    /// with a fallback.
    fn refine_peaks_on_image_with_fallback(
        &self,
        corners: Vec<Corner>,
        image: ImageView<'_>,
        response: &Self::Response<'_>,
        refiner: &mut dyn CornerRefiner,
        fallback: &mut dyn CornerRefiner,
    ) -> Vec<Corner> {
        self.localize_peaks(
            corners,
            response,
            image,
            FrameMap::IDENTITY,
            refiner,
            Some(fallback),
        )
    }

    /// Attach the peak fit's own position covariance to every corner of
    /// `corners` that still sits at the subpixel position
    /// [`Self::detect_corners`] fitted, on the `image` (in the corners' frame)
    /// the response was computed from. Run it after
    /// [`Self::localize_peaks`] (or in place of it, when no image
    /// refiner runs), once the response is no longer borrowed: it reuses
    /// `buffers`' scratch. Call it only when the position covariance is
    /// wanted.
    ///
    /// Radon's peak fit is itself a subpixel localizer, so a Radon peak the
    /// image refiner left in place gets the peak fit's covariance; a corner
    /// the refiner moved keeps the refiner's. ChESS peaks sit on integer
    /// pixels and are not position estimates, so this does nothing for
    /// ChESS.
    #[deprecated(
        since = "2.3.0",
        note = "the position covariance does not tell accurate corners from inaccurate ones; use one constant: the localization error of the saddle-point refiner is about 0.05 px per axis on real images"
    )]
    fn attach_peak_covariance(
        &self,
        corners: &mut [Corner],
        image: ImageView<'_>,
        params: &Self::Params,
        buffers: &mut Self::Buffers,
    ) {
        let _ = (corners, image, params, buffers);
    }
}

/// Reusable scratch for [`ChessDetector`]: the response maps the trait's
/// `Response<'a> = &'a ResponseMap` borrows across the two stages. A map's
/// allocation is kept and reused while the frames (or patches) fit in it.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct ChessBuffers {
    /// Dense ChESS response from the most recent
    /// [`ChessDetector::compute_response`] call.
    pub response: ResponseMap,
    /// Response of the most recent
    /// [`ChessDetector::compute_response_patch`](DenseDetector::compute_response_patch)
    /// call. Separate from `response`, so patches do not shrink the
    /// full-frame map between two frames.
    patch: ResponseMap,
}

/// Zero-sized [`DenseDetector`] implementor for the ChESS kernel.
///
/// Wraps the canonical 16-sample ring response
/// ([`crate::chess_response_u8`]) and the
/// threshold + NMS + cluster-filter peak detector
/// ([`crate::detect_peaks_from_response_with_refine_radius`]). Its
/// peaks sit on integer pixels; the center-of-mass localizer or an image
/// refiner gives them a subpixel position through
/// [`DenseDetector::localize_peaks`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ChessDetector;

impl private::Sealed for ChessDetector {}

impl DenseDetector for ChessDetector {
    type Params = ChessParams;
    type Buffers = ChessBuffers;
    type Response<'a> = &'a ResponseMap;

    fn compute_response<'a>(
        &self,
        view: ImageView<'_>,
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a> {
        let map = &mut buffers.response;
        chess_response_u8_into(view.data, view.width, view.height, params, map);
        &buffers.response
    }

    fn detect_corners(
        &self,
        response: &Self::Response<'_>,
        params: &Self::Params,
        refine_border: i32,
    ) -> Vec<Corner> {
        detect_peaks_from_response_with_refine_radius(response, params, refine_border)
    }

    fn detect_corners_with_rejects(
        &self,
        response: &Self::Response<'_>,
        params: &Self::Params,
        refine_border: i32,
    ) -> (Vec<Corner>, PeakRejects) {
        let mut rejects = PeakRejects::default();
        let corners = search_chess_peaks(response, params, refine_border, &mut rejects);
        (corners, rejects)
    }

    fn acceptance_threshold(&self, params: &Self::Params, _strongest: f32) -> f32 {
        response_floor(params)
    }

    fn response_map(&self, response: &Self::Response<'_>) -> ResponseMap {
        (*response).clone()
    }

    fn strongest_response(&self, response: &Self::Response<'_>) -> f32 {
        strongest(response.data())
    }

    fn compute_response_patch<'a>(
        &self,
        base: ImageView<'_>,
        roi: (i32, i32, i32, i32),
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a> {
        // ChESS has a dedicated patch kernel that reaches outside the
        // ROI to compute response values near its borders, so the
        // patch output overlaps numerically with the full-frame
        // response inside the ROI. Copy-then-compute would break that
        // invariant (and the snapshot regression that pins it).
        let (x0, y0, x1, y1) = roi;
        let roi_obj = Roi::new(
            x0.max(0) as usize,
            y0.max(0) as usize,
            x1.max(0) as usize,
            y1.max(0) as usize,
        );
        let map = &mut buffers.patch;
        match roi_obj {
            Some(roi) => {
                chess_response_u8_patch_into(base.data, base.width, base.height, params, roi, map);
            }
            None => *map = ResponseMap::default(),
        }
        map
    }

    fn roi_border(&self, params: &Self::Params) -> i32 {
        (params.nms_radius as i32).max(0)
    }

    fn localize_peaks(
        &self,
        peaks: Vec<Corner>,
        response: &Self::Response<'_>,
        image: ImageView<'_>,
        frame: FrameMap,
        refiner: &mut dyn CornerRefiner,
        fallback: Option<&mut dyn CornerRefiner>,
    ) -> Vec<Corner> {
        let mut ctx = RefineContext::new(Some(image), Some(response));
        ctx.response_frame = frame;
        refine_corners(corners_to_image(peaks, frame), ctx, refiner, fallback)
    }
}

/// The largest of `values`, at least `0`.
fn strongest(values: &[f32]) -> f32 {
    values.iter().copied().fold(0.0, f32::max)
}

/// Map the positions of `corners` from the fine frame of `frame` to its
/// coarse one.
fn corners_to_image(mut corners: Vec<Corner>, frame: FrameMap) -> Vec<Corner> {
    for c in &mut corners {
        [c.x, c.y] = frame.to_coarse([c.x, c.y]);
    }
    corners
}

/// Zero-sized [`DenseDetector`] implementor for the whole-image
/// Duda-Frese Radon kernel.
///
/// Wraps [`crate::radon_response_u8`] (SAT-based dense
/// response) and [`crate::detect_peaks_from_radon`]
/// (threshold, NMS, 3-point Gaussian peak-fit on the working-resolution
/// map). Output [`Corner`] positions are in the input-image frame: the
/// Radon peak detector divides by `image_upsample` internally.
#[derive(Debug, Default, Clone, Copy)]
pub struct RadonDetector;

impl private::Sealed for RadonDetector {}

impl DenseDetector for RadonDetector {
    type Params = RadonDetectorParams;
    type Buffers = RadonBuffers;
    type Response<'a> = RadonResponseView<'a>;

    fn compute_response<'a>(
        &self,
        view: ImageView<'_>,
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a> {
        radon_response_u8(view.data, view.width, view.height, params, buffers)
    }

    fn detect_corners(
        &self,
        response: &Self::Response<'_>,
        params: &Self::Params,
        _refine_border: i32,
    ) -> Vec<Corner> {
        // Radon's working-resolution border already absorbs the
        // ray_radius + nms + 3-point-fit margin internally, and the
        // returned peak positions are in input-image coordinates
        // (post `image_upsample` division). An additional refiner
        // border argument expressed in *base-image pixels* doesn't
        // map cleanly onto the working-resolution peak detector and
        // is ignored.
        detect_peaks_from_radon(response, params)
    }

    fn detect_corners_with_rejects(
        &self,
        response: &Self::Response<'_>,
        params: &Self::Params,
        _refine_border: i32,
    ) -> (Vec<Corner>, PeakRejects) {
        let mut rejects = PeakRejects::default();
        let corners = search_radon_peaks(response, params, &mut rejects);
        (corners, rejects)
    }

    fn acceptance_threshold(&self, params: &Self::Params, strongest: f32) -> f32 {
        relative_floor(params.threshold_rel, strongest)
    }

    fn response_map(&self, response: &Self::Response<'_>) -> ResponseMap {
        response.to_response_map()
    }

    fn strongest_response(&self, response: &Self::Response<'_>) -> f32 {
        strongest(response.data())
    }

    fn compute_response_patch<'a>(
        &self,
        base: ImageView<'_>,
        roi: (i32, i32, i32, i32),
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a> {
        // Radon has no ROI-border tricks (the SAT-based kernel reads
        // only inside its input slice), so a copy-then-compute path
        // is numerically equivalent to a hypothetical patch kernel.
        //
        // The ROI patch is allocated locally; `radon_response_u8`
        // borrows `&mut buffers` for the SAT / response scratch, and
        // returning the view ties that borrow to the caller's `'a`,
        // so we cannot also keep the ROI pixels inside `buffers`.
        // The Vec is small (ROI pixel count, hundreds of bytes in
        // typical multiscale use) and the allocation cost is
        // dominated by the SAT build per ROI.
        let (x0, y0, x1, y1) = roi;
        let x0 = (x0.max(0) as usize).min(base.width);
        let y0 = (y0.max(0) as usize).min(base.height);
        let x1 = (x1.max(0) as usize).min(base.width);
        let y1 = (y1.max(0) as usize).min(base.height);
        if x1 <= x0 || y1 <= y0 {
            // Produce a degenerate 0×0 response that detect_corners
            // will see as empty.
            return radon_response_u8(&[], 0, 0, params, buffers);
        }
        let roi_w = x1 - x0;
        let roi_h = y1 - y0;
        let mut scratch = vec![0u8; roi_w * roi_h];
        for py in 0..roi_h {
            let src_off = (y0 + py) * base.width + x0;
            let dst_off = py * roi_w;
            scratch[dst_off..dst_off + roi_w].copy_from_slice(&base.data[src_off..src_off + roi_w]);
        }
        radon_response_u8(&scratch, roi_w, roi_h, params, buffers)
    }

    fn retain_frame_peaks(&self, corners: &mut Vec<Corner>, params: &Self::Params) {
        retain_above_relative_threshold(corners, params.threshold_rel);
    }

    fn roi_border(&self, params: &Self::Params) -> i32 {
        // Radon operates at working resolution; the ROI is sliced in
        // base-image pixels, so the border-in-base-pixels accounts
        // for the working-resolution support divided by the
        // upsample. ray_radius and nms_radius are in working pixels;
        // the extra +1 is the pixel `detect_peaks_from_radon` reserves
        // for its 3-point peak fit — its scan starts at
        // `ray + nms + 1`, so the margin must cover that pixel too or
        // a peak on the ROI boundary falls in the excluded border.
        let up = params.image_upsample_clamped() as i32;
        let ray = params.ray_radius_clamped() as i32;
        let nms = params.nms_radius as i32;
        (((ray + nms + 1) + up - 1) / up).max(0)
    }

    fn localize_peaks(
        &self,
        peaks: Vec<Corner>,
        _response: &Self::Response<'_>,
        image: ImageView<'_>,
        frame: FrameMap,
        refiner: &mut dyn CornerRefiner,
        _fallback: Option<&mut dyn CornerRefiner>,
    ) -> Vec<Corner> {
        let mut corners = corners_to_image(peaks, frame);
        // The working-resolution Radon response is not a `ResponseMap`
        // in the peaks' frame, so the refiner sees the image only. A
        // refined position replaces the peak fit only when the refiner
        // converged: the saddle-point refiner's integer-grid fallback
        // (re-centring did not converge) is less accurate than the peak
        // fit it would replace.
        let ctx = RefineContext::new(Some(image), None);
        let results = refine_each(refiner, ctx, &corners);
        for (c, res) in corners.iter_mut().zip(results) {
            if res.status == RefineStatus::Accepted && res.converged {
                c.x = res.x;
                c.y = res.y;
                c.model = res.model;
                c.at_peak_fit = false;
            } else {
                c.at_fallback = true;
            }
        }
        corners
    }

    fn attach_peak_covariance(
        &self,
        corners: &mut [Corner],
        image: ImageView<'_>,
        params: &Self::Params,
        buffers: &mut Self::Buffers,
    ) {
        attach_peak_fit_covariances(corners, image, params, buffers);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::radon::test_fixtures::synthetic_chessboard_aa;

    /// Smoke test: both detectors return at least one corner on the
    /// shared synthetic anti-aliased chessboard fixture, end to end
    /// through the [`DenseDetector`] trait. The snapshot test in the
    /// facade is the real numerical regression gate; this only
    /// guards the trait wiring.
    #[test]
    fn dense_detector_trait_drives_both_implementors() {
        const SIZE: usize = 65;
        const CELL: usize = 8;
        let img = synthetic_chessboard_aa(SIZE, CELL, (32.35, 32.8), 30, 230);
        let view = ImageView::from_u8_slice(SIZE, SIZE, &img).expect("view");

        // ChESS path.
        let chess_params = ChessParams::default();
        let mut chess_buffers = ChessBuffers::default();
        let chess = ChessDetector;
        let resp = chess.compute_response(view, &chess_params, &mut chess_buffers);
        let chess_corners = chess.detect_corners(&resp, &chess_params, 0);
        assert!(
            !chess_corners.is_empty(),
            "ChessDetector returned no corners on synthetic chessboard"
        );

        // Radon path.
        let radon_params = RadonDetectorParams {
            image_upsample: 2,
            ..RadonDetectorParams::default()
        };
        let mut radon_buffers = RadonBuffers::default();
        let radon = RadonDetector;
        let resp = radon.compute_response(view, &radon_params, &mut radon_buffers);
        let radon_corners = radon.detect_corners(&resp, &radon_params, 0);
        assert!(
            !radon_corners.is_empty(),
            "RadonDetector returned no corners on synthetic chessboard"
        );
    }

    /// Radon image refinement never drops a peak: the saddle-point refiner
    /// moves the corners it refines to convergence (and attaches their
    /// covariance), every other corner — and every corner under a refiner
    /// that reports no covariance — keeps its peak-fit position.
    #[test]
    #[allow(deprecated)]
    fn radon_refinement_keeps_peaks_without_a_covariance() {
        use crate::refine::{
            CenterOfMassConfig, CenterOfMassRefiner, Refiner, RefinerKind, SaddlePointConfig,
        };
        const SIZE: usize = 65;
        let img = synthetic_chessboard_aa(SIZE, 8, (32.35, 32.8), 30, 230);
        let view = ImageView::from_u8_slice(SIZE, SIZE, &img).expect("view");
        let params = RadonDetectorParams::default();
        let mut buffers = RadonBuffers::default();
        let resp = RadonDetector.compute_response(view, &params, &mut buffers);
        let peaks = RadonDetector.detect_corners(&resp, &params, 0);
        assert!(peaks.len() > 10);

        let mut sp = Refiner::from_kind(RefinerKind::SaddlePoint(SaddlePointConfig::default()))
            .with_covariance(true);
        let refined = RadonDetector.refine_peaks_on_image(peaks.clone(), view, &resp, &mut sp);
        assert_eq!(refined.len(), peaks.len());
        let mut moved = 0;
        for (p, r) in peaks.iter().zip(&refined) {
            assert_eq!(p.strength, r.strength);
            if r.noise_covariance_per_unit_variance().is_some() {
                moved += 1;
                assert!((p.x - r.x).abs() < 0.5 && (p.y - r.y).abs() < 0.5);
            } else {
                assert_eq!((p.x, p.y), (r.x, r.y));
            }
        }
        assert!(
            moved * 2 > peaks.len(),
            "{moved} of {} refined",
            peaks.len()
        );

        let mut com =
            Refiner::CenterOfMass(CenterOfMassRefiner::new(CenterOfMassConfig::default()))
                .with_covariance(true);
        let kept = RadonDetector.refine_peaks_on_image(peaks.clone(), view, &resp, &mut com);
        assert_eq!(kept.len(), peaks.len());
        for (p, k) in peaks.iter().zip(&kept) {
            assert_eq!((p.x, p.y), (k.x, k.y));
            assert!(k.noise_covariance_per_unit_variance().is_none());
        }
    }

    /// The peak-fit covariance goes to every peak the image refiner left in
    /// place and to no corner it moved; ChESS peaks never get one.
    #[test]
    #[allow(deprecated)]
    fn peak_covariance_attaches_to_unmoved_radon_peaks_only() {
        use crate::refine::{Refiner, RefinerKind, SaddlePointConfig};
        const SIZE: usize = 65;
        let img = synthetic_chessboard_aa(SIZE, 8, (32.35, 32.8), 30, 230);
        let view = ImageView::from_u8_slice(SIZE, SIZE, &img).expect("view");
        let params = RadonDetectorParams::default();
        let mut buffers = RadonBuffers::default();
        let resp = RadonDetector.compute_response(view, &params, &mut buffers);
        let peaks = RadonDetector.detect_corners(&resp, &params, 0);
        let mut sp = Refiner::from_kind(RefinerKind::SaddlePoint(SaddlePointConfig::default()))
            .with_covariance(true);
        let refined = RadonDetector.refine_peaks_on_image(peaks.clone(), view, &resp, &mut sp);

        let mut attached = refined.clone();
        RadonDetector.attach_peak_covariance(&mut attached, view, &params, &mut buffers);
        // Peaks the refiner moved keep its covariance; one it left in place
        // would get the peak fit's (checked below without a refiner).
        let mut moved = 0;
        for ((p, r), a) in peaks.iter().zip(&refined).zip(&attached) {
            assert_eq!((r.x, r.y), (a.x, a.y));
            if r.at_peak_fit {
                assert_eq!((p.x, p.y), (a.x, a.y));
                assert!(a.model.is_some());
            } else {
                moved += 1;
                assert_eq!(a.model, r.model);
            }
        }
        assert!(moved > 0);

        // Without an image refiner every peak gets the peak-fit covariance,
        // the model the per-corner peak-fit covariance attaches.
        let mut fit_only = peaks.clone();
        RadonDetector.attach_peak_covariance(&mut fit_only, view, &params, &mut buffers);
        for (p, a) in peaks.iter().zip(&fit_only) {
            let single = crate::detect::radon::detect::peak_fit_covariance(
                &view,
                [p.x, p.y],
                &params,
                &mut crate::detect::radon::detect::PeakFitScratch::default(),
            );
            assert!(a.model.is_some());
            assert_eq!(a.model, single);
        }

        let chess_params = ChessParams::default();
        let mut chess_buffers = ChessBuffers::default();
        let resp = ChessDetector.compute_response(view, &chess_params, &mut chess_buffers);
        let mut chess_peaks = ChessDetector.detect_corners(&resp, &chess_params, 0);
        assert!(!chess_peaks.is_empty());
        ChessDetector.attach_peak_covariance(
            &mut chess_peaks,
            view,
            &chess_params,
            &mut chess_buffers,
        );
        assert!(chess_peaks.iter().all(|c| c.model.is_none()));
    }

    /// A second smoke test that pins the buffer-reuse semantics: a
    /// fresh `ChessBuffers::default()` must produce a valid response
    /// before any explicit initialisation, and a second call on the
    /// same buffer must continue to work.
    #[test]
    fn chess_buffers_default_supports_first_use_and_reuse() {
        const SIZE: usize = 33;
        const CELL: usize = 6;
        let img_a = synthetic_chessboard_aa(SIZE, CELL, (16.4, 16.1), 30, 230);
        let img_b = synthetic_chessboard_aa(SIZE, CELL, (16.7, 16.2), 30, 230);
        let view_a = ImageView::from_u8_slice(SIZE, SIZE, &img_a).expect("view");
        let view_b = ImageView::from_u8_slice(SIZE, SIZE, &img_b).expect("view");
        let params = ChessParams::default();
        let mut buffers = ChessBuffers::default();
        let chess = ChessDetector;

        let resp_a = chess.compute_response(view_a, &params, &mut buffers);
        let n_a = chess.detect_corners(&resp_a, &params, 0).len();
        assert!(n_a > 0);

        let resp_b = chess.compute_response(view_b, &params, &mut buffers);
        let n_b = chess.detect_corners(&resp_b, &params, 0).len();
        assert!(n_b > 0);
    }
}
