//! Corner detection utilities built on top of the dense ChESS response map.
// The settings that become constants keep working until 3.0.
#![allow(deprecated)]

use super::response::chess_response_u8;
use crate::detect::{count_positive_neighbors, is_local_max, Corner, CornerDescriptor, RejectSink};
use crate::imageview::ImageView;
use crate::orientation::describe_corners;
use crate::refine::{
    refine_each, CenterOfMassRefiner, CornerRefiner, RefineContext, RefineResult, RefineStatus,
};
use crate::{ChessParams, ResponseMap};

#[cfg(feature = "tracing")]
use tracing::instrument;

/// Response pixels [`detect_peaks_from_response_with_refine_radius`] tests
/// against the threshold together: it skips a block with none above.
const SCAN_BLOCK: usize = 32;

/// Compute corners starting from an 8-bit grayscale image.
///
/// This is a convenience that combines:
/// - chess_response_u8 (dense response map)
/// - thresholding + NMS
/// - the center-of-mass localizer configured by [`ChessParams::center_of_mass`]
///
/// # Panics
///
/// Panics if `img.len() != w * h`.
pub fn find_corners_u8(
    img: &[u8],
    w: usize,
    h: usize,
    params: &ChessParams,
) -> Vec<CornerDescriptor> {
    assert_eq!(
        img.len(),
        w * h,
        "find_corners_u8: img.len() ({}) must equal w*h ({w} * {h} = {})",
        img.len(),
        w * h,
    );
    // Descriptors from `describe_corners` carry no covariance (it needs the
    // image noise level), so none is computed.
    let mut refiner = CenterOfMassRefiner::new(params.center_of_mass);
    find_corners_u8_with_refiner(img, w, h, params, &mut refiner)
}

/// Compute corners starting from an 8-bit grayscale image using the given refiner.
pub(crate) fn find_corners_u8_with_refiner(
    img: &[u8],
    w: usize,
    h: usize,
    params: &ChessParams,
    refiner: &mut dyn CornerRefiner,
) -> Vec<CornerDescriptor> {
    let resp = chess_response_u8(img, w, h, params);
    let image =
        ImageView::from_u8_slice(w, h, img).expect("image dimensions must match buffer length");
    let corners = detect_corners_from_response_with_refiner(&resp, params, Some(image), refiner);
    let desc_radius = params.ring_radius();
    describe_corners(img, w, h, desc_radius, corners, params.orientation_method)
}

/// Core detector: run NMS + the center-of-mass localizer on an existing
/// response map.
///
/// Useful if you want to reuse the response map for debugging or tuning. Honors
/// the absolute response threshold, enforces the configurable NMS radius, and
/// rejects isolated responses via `min_cluster_size`.
pub fn detect_corners_from_response(resp: &ResponseMap, params: &ChessParams) -> Vec<Corner> {
    let mut refiner = CenterOfMassRefiner::new(params.center_of_mass);
    detect_corners_from_response_with_refiner(resp, params, None, &mut refiner)
}

/// Detector variant that localizes the peaks with `refiner` — the
/// center-of-mass localizer or an image refiner — instead of
/// [`ChessParams::center_of_mass`].
///
/// Wires [`detect_peaks_from_response_with_refine_radius`] (stage 1:
/// threshold + NMS + cluster-filter on the response map) into
/// [`refine_corners_on_image`] (stage 2: image-domain subpixel
/// refinement). The two stages are available individually for callers
/// that want to inspect or replace either half.
pub fn detect_corners_from_response_with_refiner(
    resp: &ResponseMap,
    params: &ChessParams,
    image: Option<ImageView<'_>>,
    refiner: &mut dyn CornerRefiner,
) -> Vec<Corner> {
    let peaks = detect_peaks_from_response_with_refine_radius(resp, params, refiner.radius());
    refine_corners_on_image(peaks, image, Some(resp), refiner)
}

/// Stage 1 of ChESS detection: threshold + NMS + cluster-filter on the
/// response map.
///
/// Returns peaks at integer coordinates (cast to `f32`) with the raw
/// response value as `strength`. The refiner is **not** consulted at
/// this stage — image-domain subpixel refinement runs separately in
/// [`refine_corners_on_image`].
///
/// A peak keeps a margin of the NMS radius plus `refine_radius` pixels to
/// the part of the map that holds responses, so its whole NMS window is
/// evaluated and a refiner with that patch half-width can operate on it.
/// Pass `refine_radius = 0` when no refiner needs the extra border. In a
/// whole-image map, responses start a ring radius from the image border; in
/// a [`chess_response_u8_patch`](crate::chess_response_u8_patch) map they
/// reach the patch edge except where the patch touches that border, so an
/// ROI finds exactly the full-frame peaks that lie this margin inside it.
///
/// Used by the [`DenseDetector`](crate::DenseDetector) trait
/// implementor for ChESS, which threads the refiner radius from the
/// orchestrator into peak detection so the response and refinement
/// stages address the same valid pixel region. See
/// [`detect_corners_from_response_with_refiner`] for the fused
/// variant that combines both stages.
#[cfg_attr(
    feature = "tracing",
    instrument(level = "debug", skip(resp, params), fields(w = resp.w, h = resp.h))
)]
pub fn detect_peaks_from_response_with_refine_radius(
    resp: &ResponseMap,
    params: &ChessParams,
    refine_radius: i32,
) -> Vec<Corner> {
    search_peaks(resp, params, refine_radius, &mut ())
}

/// The acceptance threshold on the response: a peak must exceed it.
pub(crate) fn response_floor(params: &ChessParams) -> f32 {
    params.threshold.max(0.0)
}

/// [`detect_peaks_from_response_with_refine_radius`], reporting the
/// candidates it drops to `rejects`.
pub(crate) fn search_peaks(
    resp: &ResponseMap,
    params: &ChessParams,
    refine_radius: i32,
    rejects: &mut impl RejectSink,
) -> Vec<Corner> {
    let w = resp.w;
    let h = resp.h;

    if w == 0 || h == 0 {
        return Vec::new();
    }

    // Absolute response floor. The paper's acceptance criterion is
    // "R > 0", so we use a strict comparison below; the default
    // `threshold = 0.0` reduces to "accept any strictly positive
    // response", the paper's contract.
    let thr = response_floor(params);

    let nms_r = params.nms_radius as i32;
    let ring_r = params.ring_radius() as usize;

    // Stay far enough inside the responses to have a full NMS window and a
    // full refinement window.
    let [vx0, vy0, vx1, vy1] = resp.valid.unwrap_or([
        ring_r,
        ring_r,
        w.saturating_sub(ring_r),
        h.saturating_sub(ring_r),
    ]);
    let margin = nms_r.saturating_add(refine_radius).max(0) as usize;
    let xs = vx0 + margin..vx1.saturating_sub(margin);
    let ys = vy0 + margin..vy1.saturating_sub(margin);
    if xs.is_empty() {
        return Vec::new();
    }

    let mut corners = Vec::new();

    for y in ys {
        let row = &resp.data[y * w..(y + 1) * w][xs.clone()];
        for (block, values) in row.chunks(SCAN_BLOCK).enumerate() {
            // Without an early exit, so that the compiler vectorizes it.
            if values.iter().fold(true, |none, &v| none & (v <= thr)) {
                continue;
            }
            for (i, &v) in values.iter().enumerate() {
                if v <= thr {
                    continue;
                }
                let x = xs.start + block * SCAN_BLOCK + i;

                // Local maximum in NMS window
                if !is_local_max(resp.data(), resp.w, resp.h, x, y, nms_r, v) {
                    continue;
                }

                // Reject isolated pixels: require a minimum number of positive
                // neighbors in the same NMS window.
                let cluster_size =
                    count_positive_neighbors(resp.data(), resp.w, resp.h, x, y, nms_r);
                if cluster_size < params.min_cluster_size {
                    rejects.isolated();
                    continue;
                }

                corners.push(Corner::new(x as f32, y as f32, v));
            }
        }
    }

    corners
}

/// Stage 2 of detection: subpixel localization of the peaks with
/// `refiner` — the ChESS center-of-mass localizer, which reads `response`,
/// or an image refiner, which reads `image`.
///
/// Detector-agnostic: works on any `Vec<Corner>` regardless of whether
/// the peaks came from the ChESS or Radon detector. Each input peak
/// is fed to `refiner` with a [`RefineContext`] containing the image
/// view and the optional response map. Peaks the refiner rejects
/// (status not [`RefineStatus::Accepted`]) are dropped from the
/// output; accepted peaks are emitted with their refined subpixel
/// `(x, y)`, the **input** `strength` (the refiner does not
/// rescore the peak strength), and the refiner's
/// covariance model ([`Corner::position_covariance`]).
///
/// Output order matches the order of the input vector — necessary for
/// downstream stages that assume a stable scan order — with or without
/// the `rayon` feature, which refines large sets on several threads.
#[cfg_attr(
    feature = "tracing",
    instrument(level = "debug", skip(corners, image, response, refiner))
)]
pub fn refine_corners_on_image(
    corners: Vec<Corner>,
    image: Option<ImageView<'_>>,
    response: Option<&ResponseMap>,
    refiner: &mut dyn CornerRefiner,
) -> Vec<Corner> {
    refine_corners(corners, RefineContext::new(image, response), refiner, None)
}

/// [`refine_corners_on_image`] with a second refiner for the peaks the first
/// rejects or does not converge on.
///
/// Each peak is refined with `refiner`. A peak it rejects, or accepts
/// without converging (the saddle-point refiner's integer-grid fit when
/// re-centring fails, which carries no covariance), is refined with
/// `fallback` from the input peak position and takes that result when
/// `fallback` accepts it; otherwise it keeps `refiner`'s result, so a
/// non-converged peak stays at its `refiner` position and a rejected one is
/// dropped. The output is therefore every corner [`refine_corners_on_image`]
/// returns with `refiner`, plus the corners only `fallback` localized, in
/// input order; only the positions (and covariance models) of non-converged
/// corners can differ.
///
/// The facade uses it to keep the ChESS center of mass for the corners an
/// image refiner rejects or does not converge on.
#[cfg_attr(
    feature = "tracing",
    instrument(level = "debug", skip(corners, image, response, refiner, fallback))
)]
pub fn refine_corners_on_image_with_fallback(
    corners: Vec<Corner>,
    image: Option<ImageView<'_>>,
    response: Option<&ResponseMap>,
    refiner: &mut dyn CornerRefiner,
    fallback: &mut dyn CornerRefiner,
) -> Vec<Corner> {
    let ctx = RefineContext::new(image, response);
    refine_corners(corners, ctx, refiner, Some(fallback))
}

/// [`refine_corners_on_image`], or
/// [`refine_corners_on_image_with_fallback`] when `fallback` is given.
pub(crate) fn refine_corners(
    corners: Vec<Corner>,
    ctx: RefineContext<'_>,
    refiner: &mut dyn CornerRefiner,
    fallback: Option<&mut dyn CornerRefiner>,
) -> Vec<Corner> {
    let mut results = refine_each(refiner, ctx, &corners);
    if let Some(fallback) = fallback {
        let unsettled: Vec<usize> = results
            .iter()
            .enumerate()
            .filter(|(_, res)| !(res.status == RefineStatus::Accepted && res.converged))
            .map(|(i, _)| i)
            .collect();
        let retry: Vec<Corner> = unsettled.iter().map(|&i| corners[i].clone()).collect();
        for (i, res) in unsettled
            .into_iter()
            .zip(refine_each(fallback, ctx, &retry))
        {
            if res.status == RefineStatus::Accepted {
                results[i] = RefineResult {
                    converged: false,
                    ..res
                };
            }
        }
    }
    results
        .into_iter()
        .zip(&corners)
        .filter(|(res, _)| res.status == RefineStatus::Accepted)
        .map(|(res, c)| {
            let mut refined = Corner::new(res.x, res.y, c.strength);
            refined.model = res.model;
            refined.at_fallback = !res.converged;
            refined
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::chess::response::{
        chess_response_u8_into, chess_response_u8_patch, chess_response_u8_patch_into, Roi,
    };
    use crate::refine::{
        CenterOfMassConfig, CenterOfMassRefiner, RefineContext, RefineStatus, Refiner,
    };
    use image::{GrayImage, Luma};

    fn make_quadrant_corner(size: u32, dark: u8, bright: u8) -> GrayImage {
        let mut img = GrayImage::from_pixel(size, size, Luma([dark]));
        let mid = size / 2;
        for y in 0..size {
            for x in 0..size {
                let in_top = y < mid;
                let in_left = x < mid;
                if in_top ^ in_left {
                    img.put_pixel(x, y, Luma([bright]));
                }
            }
        }
        img
    }

    /// Skipping blocks below the threshold changes nothing: the peaks are
    /// those of a scan that tests every pixel, for sparse and dense maps,
    /// any row remainder and responses that are not a number.
    #[test]
    fn peaks_match_a_scan_of_every_pixel() {
        let mut state = 1u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state >> 32
        };
        let params = ChessParams {
            threshold: 30.0,
            ..ChessParams::default()
        };
        let border = (params.ring_radius() + params.nms_radius) as usize;
        let mut found = 0;
        for one_in in [1, 4, 40, 400] {
            for w in 2 * border + 1..2 * border + 2 * SCAN_BLOCK + 3 {
                let h = 2 * border + 9;
                let value = |_| match next() {
                    v if v % one_in != 0 => -((v % 100) as f32),
                    v if v % 97 == 0 => f32::NAN,
                    v => (v % 61) as f32,
                };
                let resp = ResponseMap::new(w, h, (0..w * h).map(value).collect());

                let mut expected = Vec::new();
                for y in border..h - border {
                    for x in border..w - border {
                        let v = resp.at(x, y);
                        let r = params.nms_radius as i32;
                        let above = v > params.threshold || v.is_nan();
                        if above
                            && is_local_max(resp.data(), w, h, x, y, r, v)
                            && count_positive_neighbors(resp.data(), w, h, x, y, r)
                                >= params.min_cluster_size
                        {
                            expected.push([x as f32, y as f32, v].map(f32::to_bits));
                        }
                    }
                }
                let peaks = detect_peaks_from_response_with_refine_radius(&resp, &params, 0);
                let peaks: Vec<_> = peaks
                    .iter()
                    .map(|c| [c.x, c.y, c.strength].map(f32::to_bits))
                    .collect();
                assert_eq!(peaks, expected, "{w}x{h}, one in {one_in}");
                found += peaks.len();
            }
        }
        assert!(found > 100, "{found} peaks");
    }

    /// A map reused between ROIs and whole images gives the peaks of a fresh
    /// map each time: where its responses are valid never carries over.
    #[test]
    fn reused_maps_give_the_peaks_of_fresh_maps() {
        let (w, h) = (96, 80);
        let img = chess_corners_testutil::textured_image(w, h, 3);
        let params = ChessParams::default();
        let peaks = |resp: &ResponseMap| -> Vec<[u32; 3]> {
            detect_peaks_from_response_with_refine_radius(resp, &params, 0)
                .iter()
                .map(|c| [c.x, c.y, c.strength].map(f32::to_bits))
                .collect()
        };
        // Inside the image, at its corner, all of it, and outside it.
        let rois = [
            (20, 20, 70, 60),
            (0, 0, 40, 40),
            (0, 0, w, h),
            (w, h, w + 9, h + 9),
        ];
        let mut map = ResponseMap::default();
        let mut found = 0;
        for (x0, y0, x1, y1) in rois {
            let roi = Roi::new(x0, y0, x1, y1).unwrap();
            chess_response_u8_patch_into(&img, w, h, &params, roi, &mut map);
            let fresh = chess_response_u8_patch(&img, w, h, &params, roi);
            assert_eq!(peaks(&map), peaks(&fresh), "{roi:?}");
            found += peaks(&map).len();

            chess_response_u8_into(&img, w, h, &params, &mut map);
            let fresh = chess_response_u8(&img, w, h, &params);
            assert_eq!(peaks(&map), peaks(&fresh), "whole image after {roi:?}");
            found += peaks(&map).len();
        }
        assert!(found > 50, "{found} peaks");
    }

    /// A peak the primary refiner accepts keeps the primary's result; a peak
    /// it rejects gets the fallback's.
    #[test]
    fn rejected_peaks_fall_back_and_accepted_peaks_are_unchanged() {
        use crate::refine::{SaddlePointConfig, SaddlePointRefiner};

        let size = 32u32;
        let img = make_quadrant_corner(size, 20, 220);
        let view = ImageView::from_u8_slice(size as usize, size as usize, img.as_raw()).unwrap();
        let params = ChessParams::default();
        let resp = chess_response_u8(img.as_raw(), size as usize, size as usize, &params);
        let peaks = vec![Corner::new(16.0, 16.0, 1.0)];
        let bits = |c: &[Corner]| -> Vec<[u32; 2]> {
            c.iter().map(|c| [c.x.to_bits(), c.y.to_bits()]).collect()
        };
        let saddle = || SaddlePointRefiner::new(SaddlePointConfig::default());
        let com = || CenterOfMassRefiner::new(Default::default());

        // Accepted by the primary: the fallback changes nothing.
        let primary =
            refine_corners_on_image(peaks.clone(), Some(view), Some(&resp), &mut saddle());
        assert_eq!(primary.len(), 1);
        let with_fallback = refine_corners_on_image_with_fallback(
            peaks.clone(),
            Some(view),
            Some(&resp),
            &mut saddle(),
            &mut com(),
        );
        assert_eq!(bits(&with_fallback), bits(&primary));

        // Rejected by the primary (a radius-0 fit rejects every seed): the
        // fallback's position, where dropping would lose the corner.
        let cfg = SaddlePointConfig {
            radius: 0,
            ..Default::default()
        };
        let rejecting = || SaddlePointRefiner::new(cfg);
        let dropped =
            refine_corners_on_image(peaks.clone(), Some(view), Some(&resp), &mut rejecting());
        assert!(dropped.is_empty());
        let fallback_only =
            refine_corners_on_image(peaks.clone(), Some(view), Some(&resp), &mut com());
        assert_eq!(fallback_only.len(), 1);
        let kept = refine_corners_on_image_with_fallback(
            peaks,
            Some(view),
            Some(&resp),
            &mut rejecting(),
            &mut com(),
        );
        assert_eq!(bits(&kept), bits(&fallback_only));
    }

    /// Covariance-reporting refiners for the non-convergence tests: the
    /// saddle-point image refiner and the center-of-mass fallback.
    fn reporting_refiners() -> (Refiner, Refiner) {
        use crate::refine::RefinerKind;
        let saddle = Refiner::from_kind(RefinerKind::SaddlePoint(Default::default()));
        let com = Refiner::CenterOfMass(CenterOfMassRefiner::new(Default::default()));
        (saddle.with_covariance(true), com.with_covariance(true))
    }

    /// Position bits and covariance model of each corner.
    fn exact(c: &[Corner]) -> Vec<([u32; 2], Option<crate::uncertainty::CovarianceModel>)> {
        c.iter()
            .map(|c| ([c.x.to_bits(), c.y.to_bits()], c.model))
            .collect()
    }

    /// A peak the primary refiner accepts without converging (its
    /// integer-grid fit, no covariance) takes the fallback's result, with
    /// the fallback's covariance.
    #[test]
    fn non_converged_peaks_take_the_fallback_result() {
        use chess_corners_testutil::{aa_chessboard, add_gaussian_noise, gaussian_blur};

        // A low-contrast, blurred, noisy corner near (14.85, 15.05).
        const SIZE: usize = 41;
        let mut img = aa_chessboard(SIZE, 10, (14.85, 15.05), 100, 150);
        gaussian_blur(&mut img, SIZE, 2.5);
        add_gaussian_noise(&mut img, 10.0, 255);
        let view = ImageView::from_u8_slice(SIZE, SIZE, &img).unwrap();
        let resp = chess_response_u8(&img, SIZE, SIZE, &ChessParams::default());
        let peaks = vec![Corner::new(15.0, 15.0, 1.0)];
        let (mut saddle, mut com) = reporting_refiners();

        let primary = saddle.refine([15.0, 15.0], RefineContext::new(Some(view), None));
        assert_eq!(primary.status, RefineStatus::Accepted);
        assert!(!primary.converged);
        assert!(primary.model.is_none());

        let fallback_only =
            refine_corners_on_image(peaks.clone(), Some(view), Some(&resp), &mut com);
        let with_fallback = refine_corners_on_image_with_fallback(
            peaks,
            Some(view),
            Some(&resp),
            &mut saddle,
            &mut com,
        );
        assert_eq!(with_fallback.len(), 1);
        assert_eq!(exact(&with_fallback), exact(&fallback_only));
        assert!(with_fallback[0].model.is_some());
    }

    /// A non-converged peak the fallback rejects keeps the primary result
    /// instead of being dropped.
    #[test]
    fn non_converged_peaks_the_fallback_rejects_keep_the_primary_result() {
        use chess_corners_testutil::{aa_chessboard, gaussian_blur};

        // A corner 0.3 px left of the seed column x = 2: every re-centred
        // window would need column −1, and the ChESS response is zero this
        // close to the border, so the center of mass has no mass.
        const SIZE: usize = 21;
        let mut img = aa_chessboard(SIZE, 10, (1.7, 10.4), 40, 200);
        gaussian_blur(&mut img, SIZE, 0.8);
        let view = ImageView::from_u8_slice(SIZE, SIZE, &img).unwrap();
        let resp = chess_response_u8(&img, SIZE, SIZE, &ChessParams::default());
        let peaks = vec![Corner::new(2.0, 10.0, 1.0)];
        let (mut saddle, mut com) = reporting_refiners();

        let ctx = RefineContext::new(Some(view), Some(&resp));
        let primary = saddle.refine([2.0, 10.0], ctx);
        assert_eq!(primary.status, RefineStatus::Accepted);
        assert!(!primary.converged);
        assert_ne!(com.refine([2.0, 10.0], ctx).status, RefineStatus::Accepted);

        let primary_only =
            refine_corners_on_image(peaks.clone(), Some(view), Some(&resp), &mut saddle);
        let with_fallback = refine_corners_on_image_with_fallback(
            peaks,
            Some(view),
            Some(&resp),
            &mut saddle,
            &mut com,
        );
        assert_eq!(with_fallback.len(), 1);
        assert_eq!(exact(&with_fallback), exact(&primary_only));
    }

    #[test]
    #[should_panic(expected = "find_corners_u8: img.len()")]
    fn find_corners_u8_panics_on_dimension_mismatch() {
        let img = vec![0u8; 10];
        let params = ChessParams::default();
        let _ = find_corners_u8(&img, 4, 4, &params);
    }

    #[test]
    fn descriptors_report_two_axes_stable() {
        use core::f32::consts::{FRAC_PI_2, PI};

        let size = 32u32;
        let params = ChessParams::default();

        let img = make_quadrant_corner(size, 20, 220);
        let corners = find_corners_u8(img.as_raw(), size as usize, size as usize, &params);
        assert!(!corners.is_empty(), "expected at least one descriptor");

        let best = corners
            .iter()
            .max_by(|a, b| a.response.partial_cmp(&b.response).unwrap())
            .expect("non-empty");
        let best_axes = best.axes.expect("orientation enabled (default config)");

        // axes[0] in [0, π), axes[1] in (axes[0], axes[0] + π)
        assert!(best_axes[0].angle >= 0.0 && best_axes[0].angle < PI);
        assert!(
            best_axes[1].angle > best_axes[0].angle && best_axes[1].angle < best_axes[0].angle + PI
        );

        // The quadrant corner has one axis horizontal (line angle 0)
        // and one vertical (line angle π/2). Accept a generous tolerance
        // because the 32×32 synthetic image is aliased.
        let near_line = |x: f32, target: f32| -> f32 {
            let xr = x.rem_euclid(PI);
            let tr = target.rem_euclid(PI);
            let d = (xr - tr).abs();
            d.min(PI - d)
        };
        // One of the two axes matches horizontal (line 0), the other vertical (line π/2).
        let horiz = near_line(best_axes[0].angle, 0.0).min(near_line(best_axes[1].angle, 0.0));
        let vert =
            near_line(best_axes[0].angle, FRAC_PI_2).min(near_line(best_axes[1].angle, FRAC_PI_2));
        assert!(
            horiz < 0.35,
            "horiz line miss: {horiz}, axes {:?}",
            best_axes
        );
        assert!(vert < 0.35, "vert line miss: {vert}, axes {:?}", best_axes);

        // Brightness shift stability: both axes survive a global
        // intensity offset.
        let mut brighter = img.clone();
        for p in brighter.pixels_mut() {
            p[0] = p[0].saturating_add(5);
        }

        let brighter_corners =
            find_corners_u8(brighter.as_raw(), size as usize, size as usize, &params);
        assert!(!brighter_corners.is_empty());
        let best_brighter = brighter_corners
            .iter()
            .max_by(|a, b| a.response.partial_cmp(&b.response).unwrap())
            .expect("non-empty brighter");
        let best_brighter_axes = best_brighter
            .axes
            .expect("orientation enabled (default config)");

        assert!((best.x - best_brighter.x).abs() < 0.5 && (best.y - best_brighter.y).abs() < 0.5);

        let da0 = near_line(best_axes[0].angle, best_brighter_axes[0].angle);
        let da1 = near_line(best_axes[1].angle, best_brighter_axes[1].angle);
        assert!(da0 < 0.35, "axis0 delta after brightness shift: {da0}");
        assert!(da1 < 0.35, "axis1 delta after brightness shift: {da1}");
    }

    #[test]
    fn default_refiner_matches_center_of_mass() {
        let mut resp = ResponseMap::new(32, 32, vec![0.0; 32 * 32]);

        let cx = 16usize;
        let cy = 16usize;
        let w = resp.w;

        resp.data[cy * w + cx] = 10.0;
        resp.data[cy * w + (cx + 1)] = 6.0;
        resp.data[(cy + 1) * w + cx] = 5.0;
        resp.data[(cy + 1) * w + (cx + 1)] = 4.0;

        let params = ChessParams::default();

        let mut refiner = CenterOfMassRefiner::new(CenterOfMassConfig::default());
        let ctx = RefineContext::new(None, Some(&resp));
        let expected = refiner.refine([cx as f32, cy as f32], ctx);
        assert_eq!(expected.status, RefineStatus::Accepted);

        let corners = detect_corners_from_response(&resp, &params);
        assert_eq!(corners.len(), 1);
        let c = &corners[0];
        assert!((c.x - expected.x).abs() < 1e-6);
        assert!((c.y - expected.y).abs() < 1e-6);
    }

    #[test]
    fn center_of_mass_radius_controls_margin() {
        let mut resp = ResponseMap::new(30, 30, vec![0.0; 30 * 30]);

        let cx = 10usize;
        let cy = 10usize;
        let w = resp.w;

        resp.data[cy * w + cx] = 10.0;
        resp.data[cy * w + (cx + 1)] = 1.0;
        resp.data[(cy + 1) * w + cx] = 1.0;

        let mut params = ChessParams {
            threshold: 0.5,
            ..Default::default()
        };

        let baseline = detect_corners_from_response(&resp, &params);
        assert_eq!(baseline.len(), 1, "expected baseline detection");

        params.center_of_mass = CenterOfMassConfig { radius: 4 };
        let shrunk = detect_corners_from_response(&resp, &params);
        assert!(
            shrunk.is_empty(),
            "larger center-of-mass radius should increase border and skip the corner"
        );
    }
}
