//! Detection in a region of interest returns the corners that detection on
//! the whole image returns there. Radon may differ near its threshold.

// An ROI returns the corners of the whole image under deprecated settings too.
#![allow(deprecated)]

use chess_corners::{
    ChessRing, CornerDescriptor, DetectionStrategy, Detector, DetectorConfig, ImageRefiner,
    MultiscaleConfig, OrientationMethod, Roi, SaddlePointConfig,
};
use chess_corners_testutil::{
    add_gaussian_noise, gaussian_blur, rotated_chessboard, textured_image,
};
use image::GrayImage;

/// Every preset, and settings that widen what a corner depends on.
fn configs() -> [(&'static str, DetectorConfig); 10] {
    let mut wide = SaddlePointConfig::default();
    (wide.radius, wide.max_offset) = (6, 6.0);
    let mut small = DetectorConfig::radon()
        .with_radon(|r| {
            r.ray_radius = 1;
            r.image_upsample = 1;
            r.response_blur_radius = 0;
        })
        .with_orientation_method(OrientationMethod::DiskFit)
        .with_merge_radius(0.0);
    (small.refiner, small.detection.nms_radius) = (None, 1);
    [
        ("fast", DetectorConfig::fast()),
        ("balanced", DetectorConfig::balanced()),
        ("thorough", DetectorConfig::thorough()),
        ("chess", DetectorConfig::chess()),
        ("radon", DetectorConfig::radon()),
        ("radon_multiscale", DetectorConfig::radon_multiscale()),
        (
            "four levels",
            DetectorConfig::balanced().with_multiscale(MultiscaleConfig::pyramid(4, 32, 5)),
        ),
        (
            "wide windows",
            DetectorConfig::balanced()
                .with_chess(|c| c.ring = ChessRing::Broad)
                .with_refiner(ImageRefiner::SaddlePoint(wide))
                .with_merge_radius(8.0),
        ),
        (
            "disk fit",
            DetectorConfig::balanced().with_orientation_method(OrientationMethod::DiskFit),
        ),
        // The orientation fit reads farther than this detector.
        ("small radon, disk fit", small),
    ]
}

fn images() -> [(&'static str, GrayImage); 4] {
    let image = |size: usize, pixels| {
        GrayImage::from_raw(size as u32, size as u32, pixels).expect("square image")
    };
    let mut board = rotated_chessboard(301, 14, (0.3, 0.7), 0.2, 60, 190);
    gaussian_blur(&mut board, 301, 1.0);
    add_gaussian_noise(&mut board, 6.0, 5);
    let mut faint = rotated_chessboard(240, 14, (0.3, 0.7), 0.54, 60, 190);
    gaussian_blur(&mut faint, 240, 1.8);
    add_gaussian_noise(&mut faint, 12.0, 5);
    let small = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testimages/small.png");
    [
        ("noisy board", image(301, board)),
        ("faint board", image(240, faint)),
        ("texture", image(270, textured_image(270, 270, 11))),
        ("small.png", image::open(small).unwrap().to_luma8()),
    ]
}

/// ROIs as `[x0, y0, x1, y1]`: along the image border and beyond it, of one
/// pixel, and at random.
fn rois(w: u32, h: u32) -> Vec<[u32; 4]> {
    let mut rois = vec![
        [0, 0, w, h],
        [0, 0, w / 3, h / 2],
        [w / 2, 0, w, h / 3],
        [0, h / 2, w / 2, h],
        [w - 60, h - 45, w + 1000, u32::MAX],
        [w / 2, h / 2, w / 2 + 1, h / 2 + 1],
        // On the faint board, Radon loses a corner at its threshold here.
        [182, 170, 193, 230],
    ];
    let mut state = 17u64;
    let mut below = |n: u32| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as u32 % n
    };
    rois.extend((0..8).map(|_| {
        let [x0, y0] = [w - 8, h - 8].map(&mut below);
        let [width, height] = [w / 2, h / 2].map(|n| 4 + below(n));
        [x0, y0, x0 + width, y0 + height]
    }));
    rois
}

/// Whether `c` lies in `roi`, or `None` on its boundary, where rounding
/// decides.
fn inside(c: &CornerDescriptor, [x0, y0, x1, y1]: [u32; 4]) -> Option<bool> {
    let depth = [
        c.x - x0 as f32,
        x1 as f32 - c.x,
        c.y - y0 as f32,
        y1 as f32 - c.y,
    ];
    let depth = depth.into_iter().fold(f32::INFINITY, f32::min);
    (depth.abs() > 1e-3).then_some(depth > 0.0)
}

/// Whether both are the same corner, up to the rounding that depends on the
/// coordinate origin. That also decides the axes where there is no corner
/// (texture), so they are compared for good fits only.
fn same(a: &CornerDescriptor, b: &CornerDescriptor) -> bool {
    let axes = a.axes.unwrap().into_iter().zip(b.axes.unwrap());
    (a.x - b.x).abs() < 1e-3
        && (a.y - b.y).abs() < 1e-3
        && a.response == b.response
        && axes.into_iter().all(|(a, b)| {
            a.fit_std_error.max(b.fit_std_error) > 0.1 || {
                let half_turns = (a.angle - b.angle) / std::f32::consts::PI;
                (half_turns - half_turns.round()).abs() < 2e-3
            }
        })
}

#[test]
fn roi_corners_are_the_whole_image_corners_inside_it() {
    for (name, cfg) in configs() {
        let mut compared = 0;
        for (image, img) in &images() {
            let (w, h) = img.dimensions();
            let mut detector = Detector::new(cfg).unwrap();
            let whole = detector.detect(img).unwrap();
            // Radon's threshold is a fraction of the strongest response in the
            // searched pixels. An ROI may add corners below the threshold of
            // the whole image, and lose those just above it. With a pyramid
            // it also adds the corners whose seed is below it.
            let (mut max_extra, mut max_lost) = (0.0, 0.0);
            if let DetectionStrategy::Radon(_) = cfg.strategy {
                let report = detector.diagnostics().report(img).unwrap();
                let floor = report.window_search.unwrap_or(report.search).threshold;
                max_lost = 1.05 * floor;
                max_extra = match cfg.multiscale {
                    MultiscaleConfig::SingleScale => floor,
                    _ => f32::INFINITY,
                };
            }
            for bounds in rois(w, h) {
                let what = format!("{image}, {name}, {bounds:?}");
                let [x0, y0, x1, y1] = bounds.map(|v| v as usize);
                let roi = Roi::new(x0, y0, x1, y1).unwrap();
                let mut found = detector.detect_roi(img, roi).unwrap();
                assert!(
                    found.iter().all(|c| inside(c, bounds) != Some(false)),
                    "{what}"
                );
                found.retain(|c| inside(c, bounds).is_some());
                let expected: Vec<_> = whole
                    .iter()
                    .filter(|c| inside(c, bounds) == Some(true))
                    .collect();
                compared += expected.len();

                for c in expected.iter().filter(|c| c.response > max_lost) {
                    assert!(found.iter().any(|f| same(f, c)), "{what}: no {c:?}");
                }
                let extra = found
                    .iter()
                    .filter(|f| !expected.iter().any(|c| same(f, c)))
                    .find(|f| f.response > max_extra);
                assert!(extra.is_none(), "{what}: {extra:?}");
            }
        }
        assert!(compared > 200, "{name}: {compared} corners");
    }
}

fn bits(corners: &[CornerDescriptor]) -> Vec<[u32; 3]> {
    corners
        .iter()
        .map(|c| [c.x, c.y, c.response].map(f32::to_bits))
        .collect()
}

/// The buffers an ROI leaves behind do not reach the next call.
#[test]
fn roi_and_whole_image_calls_mix_on_one_detector() {
    let (_, img) = &images()[0];
    let roi = Roi::new(40, 50, 200, 160).unwrap();
    for (name, cfg) in configs() {
        let fresh = || Detector::new(cfg).unwrap();
        let mut reused = fresh();
        for _ in 0..2 {
            let in_roi = reused.detect_roi(img, roi).unwrap();
            assert_eq!(
                bits(&in_roi),
                bits(&fresh().detect_roi(img, roi).unwrap()),
                "{name}"
            );
            let whole = reused.detect(img).unwrap();
            assert_eq!(bits(&whole), bits(&fresh().detect(img).unwrap()), "{name}");
        }
    }
}

#[test]
fn roi_outside_the_image_has_no_corners() {
    let (_, img) = &images()[0];
    let mut detector = Detector::with_default();
    let roi = Roi::new(301, 0, 400, 200).unwrap();
    assert!(detector.detect_roi(img, roi).unwrap().is_empty());
}
