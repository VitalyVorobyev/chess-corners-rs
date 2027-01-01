//! From the dense ChESS response map to corners: its peaks, and their subpixel
//! positions.

use super::ring::RING_RADIUS;
use crate::detect::{merge_corners, Corner, MERGE_RADIUS};
use crate::frame::FrameMap;
use crate::imageview::ImageView;
use crate::refine::{
    refine_each, CenterOfMassRefiner, CornerRefiner, RefineContext, RefineResult, RefineStatus,
    SaddlePointRefiner,
};
use crate::ResponseMap;

#[cfg(feature = "tracing")]
use tracing::instrument;

/// Response pixels [`search_peaks`] tests against the threshold together: it
/// skips a block with none above.
const SCAN_BLOCK: usize = 32;

/// Half-width of the non-maximum suppression window, in pixels.
pub const NMS_RADIUS: usize = 2;

/// Fewest positive neighbours in that window a peak needs: an isolated
/// positive pixel is noise.
const MIN_CLUSTER_SIZE: usize = 2;

/// Find the corners of `image` in its response map.
///
/// A corner is the maximum of its 5×5 neighbourhood in `response`. Its response
/// is above `threshold` and above 0, and at least two of its neighbours have
/// a positive response. Corners are returned in scan order.
///
/// Without a `refiner` the position is the center of mass of the response in
/// that neighbourhood. With one it is the saddle point of the image, which is
/// more accurate; a corner that the refiner rejects is dropped. Of corners
/// within 3 pixels of each other only the strongest stays.
///
/// # Panics
///
/// Panics if `response` has another size than `image`.
pub fn find_corners(
    image: ImageView<'_>,
    response: &ResponseMap,
    threshold: f32,
    refiner: Option<&mut SaddlePointRefiner>,
) -> Vec<Corner> {
    assert_eq!(
        (response.w, response.h),
        (image.width, image.height),
        "find_corners: the response map must have the size of the image"
    );
    let refiner: &mut dyn CornerRefiner = match refiner {
        Some(saddle) => saddle,
        None => &mut CenterOfMassRefiner,
    };
    let (peaks, _) = search_peaks(response, threshold, refiner.radius());
    let mut corners = localize_peaks(peaks, response, image, FrameMap::IDENTITY, refiner, None);
    merge_corners(&mut corners, MERGE_RADIUS)
}

/// The rows of the suppression window around `(x, y)`, which must lie inside
/// the map.
// An inclusive range costs 3% of a frame.
#[inline]
fn window(resp: &ResponseMap, x: usize, y: usize) -> impl Iterator<Item = &[f32]> {
    (y - NMS_RADIUS..y + NMS_RADIUS + 1).map(move |row| {
        let start = row * resp.w + x - NMS_RADIUS;
        &resp.data[start..start + 2 * NMS_RADIUS + 1]
    })
}

/// The peaks of `resp`, on integer pixels and in scan order, and the number of
/// local maxima above the threshold that are dropped because fewer than
/// [`MIN_CLUSTER_SIZE`] neighbours have a positive response.
///
/// A peak keeps a margin of [`NMS_RADIUS`] plus `refine_radius` pixels to
/// the part of the map that holds responses, so that its suppression window is
/// complete and a refiner with that patch half-width can place it. In a
/// whole-image map, responses start a ring radius from the image border; in the
/// map of an ROI they reach its edge except where that is the image border, so
/// an ROI has exactly the peaks of the whole image that lie this margin inside
/// it.
#[cfg_attr(
    feature = "tracing",
    instrument(level = "debug", skip(resp), fields(w = resp.w, h = resp.h))
)]
pub fn search_peaks(
    resp: &ResponseMap,
    threshold: f32,
    refine_radius: i32,
) -> (Vec<Corner>, usize) {
    let w = resp.w;
    let h = resp.h;

    if w == 0 || h == 0 {
        return (Vec::new(), 0);
    }

    // The paper accepts `R > 0`: the comparison below is strict, and a
    // negative threshold accepts no more than 0 does.
    let thr = threshold.max(0.0);

    // Stay far enough inside the responses to have a full NMS window and a
    // full refinement window.
    let [vx0, vy0, vx1, vy1] = resp.valid.unwrap_or([
        RING_RADIUS,
        RING_RADIUS,
        w.saturating_sub(RING_RADIUS),
        h.saturating_sub(RING_RADIUS),
    ]);
    let margin = NMS_RADIUS + refine_radius.max(0) as usize;
    let xs = vx0 + margin..vx1.saturating_sub(margin);
    let ys = vy0 + margin..vy1.saturating_sub(margin);
    if xs.is_empty() {
        return (Vec::new(), 0);
    }

    let mut corners = Vec::new();
    let mut isolated = 0;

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

                if window(resp, x, y).any(|row| row.iter().any(|&other| other > v)) {
                    continue;
                }
                let positive = window(resp, x, y)
                    .flatten()
                    .filter(|&&other| other > 0.0)
                    .count();
                // `v` itself is not a neighbour.
                if positive - usize::from(v > 0.0) < MIN_CLUSTER_SIZE {
                    isolated += 1;
                    continue;
                }

                corners.push(Corner::new(x as f32, y as f32, v));
            }
        }
    }

    (corners, isolated)
}

/// Give `peaks`, as [`search_peaks`] returned them for `response`, their final
/// position with `refiner`, in the frame of `image` and in input order.
///
/// `frame` places the response (the fine frame) relative to `image` (the
/// coarse frame), so the peaks may come from an upscaled copy of `image` or
/// from a tile of it: they are mapped to `image` first, an image refiner fits
/// `image`'s own pixels, and the center of mass reads the response where it is.
///
/// A peak that `refiner` rejects is dropped. With a `fallback`, a peak that
/// `refiner` rejects or does not converge on takes `fallback`'s result
/// instead, if `fallback` accepts it.
#[cfg_attr(
    feature = "tracing",
    instrument(
        level = "debug",
        skip_all,
        fields(peaks = corners.len(), fallback = fallback.is_some())
    )
)]
pub fn localize_peaks(
    mut corners: Vec<Corner>,
    response: &ResponseMap,
    image: ImageView<'_>,
    frame: FrameMap,
    refiner: &mut dyn CornerRefiner,
    fallback: Option<&mut dyn CornerRefiner>,
) -> Vec<Corner> {
    for c in &mut corners {
        [c.x, c.y] = frame.to_coarse([c.x, c.y]);
    }
    let mut ctx = RefineContext::new(Some(image), Some(response));
    ctx.response_frame = frame;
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
            refined.at_fallback = !res.converged;
            refined
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::chess::response::{
        chess_response_u8, chess_response_u8_into, chess_response_u8_patch_into, Roi,
    };
    use crate::orientation::{describe_corners, OrientationMethod};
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
        const THRESHOLD: f32 = 30.0;
        let border = RING_RADIUS + NMS_RADIUS;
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
                        let (mut maximum, mut cluster) = (true, 0);
                        for (dx, dy) in (0..25).map(|i| (i % 5, i / 5)).filter(|&d| d != (2, 2)) {
                            let other = resp.at(x + dx - 2, y + dy - 2);
                            if other > v {
                                maximum = false;
                            }
                            cluster += i32::from(other > 0.0);
                        }
                        if (v > THRESHOLD || v.is_nan()) && maximum && cluster >= 2 {
                            expected.push([x as f32, y as f32, v].map(f32::to_bits));
                        }
                    }
                }
                let peaks = search_peaks(&resp, THRESHOLD, 0).0;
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
        let view = ImageView::from_u8_slice(w, h, &img).unwrap();
        let peaks = |resp: &ResponseMap| -> Vec<[u32; 3]> {
            let (peaks, _) = search_peaks(resp, 0.0, 0);
            peaks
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
            chess_response_u8_patch_into(view, roi, &mut map);
            let mut fresh = ResponseMap::default();
            chess_response_u8_patch_into(view, roi, &mut fresh);
            assert_eq!(peaks(&map), peaks(&fresh), "{roi:?}");
            found += peaks(&map).len();

            chess_response_u8_into(view, &mut map);
            let fresh = chess_response_u8(&img, w, h);
            assert_eq!(peaks(&map), peaks(&fresh), "whole image after {roi:?}");
            found += peaks(&map).len();
        }
        assert!(found > 50, "{found} peaks");
    }

    /// Bits of the positions [`localize_peaks`] gives one peak of `img`.
    fn localize(
        img: &[u8],
        size: usize,
        peak: [f32; 2],
        refiner: &mut dyn CornerRefiner,
        fallback: Option<&mut dyn CornerRefiner>,
    ) -> Vec<[u32; 2]> {
        let view = ImageView::from_u8_slice(size, size, img).unwrap();
        let resp = chess_response_u8(img, size, size);
        let peaks = vec![Corner::new(peak[0], peak[1], 1.0)];
        localize_peaks(peaks, &resp, view, FrameMap::IDENTITY, refiner, fallback)
            .iter()
            .map(|c| [c.x.to_bits(), c.y.to_bits()])
            .collect()
    }

    /// A peak the primary refiner accepts keeps the primary's result; a peak
    /// it rejects gets the fallback's.
    #[test]
    fn rejected_peaks_fall_back_and_accepted_peaks_are_unchanged() {
        let size = 32usize;
        let img = make_quadrant_corner(size as u32, 20, 220);
        let run = |refiner: &mut dyn CornerRefiner, fall_back: bool| {
            let mut com = CenterOfMassRefiner;
            let fallback = fall_back.then_some(&mut com as &mut dyn CornerRefiner);
            localize(img.as_raw(), size, [16.0, 16.0], refiner, fallback)
        };

        // Accepted by the primary: the fallback changes nothing.
        let mut saddle = SaddlePointRefiner::new(2);
        let primary = run(&mut saddle, false);
        assert_eq!(primary.len(), 1);
        assert_eq!(run(&mut saddle, true), primary);

        // Rejected by the primary (a radius-0 fit rejects every seed): the
        // fallback's position, where dropping would lose the corner.
        let mut rejecting = SaddlePointRefiner::new(0);
        assert!(run(&mut rejecting, false).is_empty());
        let fallback_only = run(&mut CenterOfMassRefiner, false);
        assert_eq!(fallback_only.len(), 1);
        let kept = run(&mut rejecting, true);
        assert_eq!(kept, fallback_only);
    }

    /// A peak the primary refiner accepts without converging (its
    /// integer-grid fit) takes the fallback's result.
    #[test]
    fn non_converged_peaks_take_the_fallback_result() {
        use chess_corners_testutil::{aa_chessboard, add_gaussian_noise, gaussian_blur};

        // A low-contrast, blurred, noisy corner near (14.85, 15.05).
        const SIZE: usize = 41;
        let mut img = aa_chessboard(SIZE, 10, (14.85, 15.05), 100, 150);
        gaussian_blur(&mut img, SIZE, 2.5);
        add_gaussian_noise(&mut img, 10.0, 255);
        let view = ImageView::from_u8_slice(SIZE, SIZE, &img).unwrap();
        let mut saddle = SaddlePointRefiner::new(2);
        let seed = [15.0, 15.0];

        let primary = saddle.refine(seed, RefineContext::new(Some(view), None));
        assert_eq!(primary.status, RefineStatus::Accepted);
        assert!(!primary.converged);

        let fallback_only = localize(&img, SIZE, seed, &mut CenterOfMassRefiner, None);
        assert_eq!(fallback_only.len(), 1);
        let com = Some(&mut CenterOfMassRefiner as &mut dyn CornerRefiner);
        assert_eq!(localize(&img, SIZE, seed, &mut saddle, com), fallback_only);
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
        let resp = chess_response_u8(&img, SIZE, SIZE);
        let (mut saddle, mut com) = (SaddlePointRefiner::new(2), CenterOfMassRefiner);
        let seed = [2.0, 10.0];

        let ctx = RefineContext::new(Some(view), Some(&resp));
        let primary = saddle.refine(seed, ctx);
        assert_eq!(primary.status, RefineStatus::Accepted);
        assert!(!primary.converged);
        assert_ne!(com.refine(seed, ctx).status, RefineStatus::Accepted);

        let primary_only = localize(&img, SIZE, seed, &mut saddle, None);
        assert_eq!(primary_only.len(), 1);
        let with_fallback = localize(&img, SIZE, seed, &mut saddle, Some(&mut com));
        assert_eq!(with_fallback, primary_only);
    }

    #[test]
    #[should_panic(expected = "the response map must have the size of the image")]
    fn find_corners_panics_on_a_map_of_another_size() {
        let image = ImageView::from_u8_slice(20, 10, &[0; 200]).unwrap();
        find_corners(image, &chess_response_u8(&[0; 200], 10, 20), 0.0, None);
    }

    /// Two peaks: one above the threshold among positive responses, one alone.
    #[test]
    fn corners_need_the_threshold_and_positive_neighbours() {
        let mut resp = ResponseMap::new(30, 21, vec![0.0; 30 * 21]);
        for (x, y, v) in [(10, 10, 10.0), (9, 10, 4.0), (11, 10, 4.0), (20, 10, 10.0)] {
            resp.data[y * 30 + x] = v;
        }
        let blank = [0u8; 30 * 21];
        let image = ImageView::from_u8_slice(30, 21, &blank).unwrap();
        let corners = find_corners(image, &resp, 6.0, None);
        assert_eq!(corners.len(), 1);
        assert_eq!([corners[0].x, corners[0].y, corners[0].strength], [10.0; 3]);
        assert!(find_corners(image, &resp, 10.0, None).is_empty());
        assert_eq!(search_peaks(&resp, 6.0, 0).1, 1);
    }

    #[test]
    fn a_map_without_margin_has_no_peaks() {
        let resp = ResponseMap::new(8, 8, vec![1.0; 64]);
        assert!(search_peaks(&resp, 0.0, 0).0.is_empty());
    }

    #[test]
    fn descriptors_report_two_axes_stable() {
        use core::f32::consts::{FRAC_PI_2, PI};

        let size = 32u32;

        let img = make_quadrant_corner(size, 20, 220);
        let detect = |img: &GrayImage| {
            let side = size as usize;
            let view = ImageView::from_u8_slice(side, side, img).unwrap();
            let response = chess_response_u8(img, side, side);
            let corners = find_corners(view, &response, 0.0, None);
            describe_corners(view, corners, Some(OrientationMethod::RingFit))
        };
        let corners = detect(&img);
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

        let brighter_corners = detect(&brighter);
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

        let ctx = RefineContext::new(None, Some(&resp));
        let expected = CenterOfMassRefiner.refine([cx as f32, cy as f32], ctx);
        assert_eq!(expected.status, RefineStatus::Accepted);

        let blank = [0u8; 32 * 32];
        let image = ImageView::from_u8_slice(32, 32, &blank).unwrap();
        let corners = find_corners(image, &resp, 0.0, None);
        assert_eq!(corners.len(), 1);
        let c = &corners[0];
        assert!((c.x - expected.x).abs() < 1e-6);
        assert!((c.y - expected.y).abs() < 1e-6);
    }
}
