//! Integration tests for the optional pre-pipeline upscaling stage.

// It covers the deprecated Radon detector and settings too.
#![allow(deprecated)]

use chess_corners::{
    ChessError, CornerDescriptor, Detector, DetectorConfig, ImageRefiner, MultiscaleConfig,
    OnRefinerReject, SaddlePointConfig, UpscaleConfig,
};
use chess_corners_testutil::{add_gaussian_noise, optical_chessboard, Lattice};

fn detect_u8(
    img: &[u8],
    w: u32,
    h: u32,
    cfg: &DetectorConfig,
) -> Result<Vec<CornerDescriptor>, ChessError> {
    let mut detector = Detector::new(*cfg)?;
    detector.detect_u8(img, w, h)
}

/// Render a synthetic quadrant-corner tile of the given size.
///
/// Half-plane split at (size/2, size/2). in_top ^ in_left chooses
/// bright. The ChESS corner sits at `(size as f32 / 2.0 - 0.5,
/// size as f32 / 2.0 - 0.5)` (the pixel junction).
fn quadrant_corner(size: u32, dark: u8, bright: u8) -> Vec<u8> {
    let s = size as usize;
    let mut out = vec![dark; s * s];
    let mid = s / 2;
    for y in 0..s {
        for x in 0..s {
            let in_top = y < mid;
            let in_left = x < mid;
            if in_top ^ in_left {
                out[y * s + x] = bright;
            }
        }
    }
    out
}

fn low_res_cfg() -> DetectorConfig {
    // `DetectorConfig::chess()` is single-scale ChESS — no pyramid is
    // built on these small synthetic tiles, so we just need a tiny
    // absolute response floor to accept the lone synthetic corner.
    let mut cfg = DetectorConfig::chess();
    cfg.threshold = 0.01;
    cfg
}

#[test]
fn upscale_disabled_is_passthrough() {
    let size = 32u32;
    let img = quadrant_corner(size, 20, 220);
    let mut cfg = low_res_cfg();
    let baseline = detect_u8(&img, size, size, &cfg).unwrap();
    cfg.upscale = UpscaleConfig::disabled();
    let passthrough = detect_u8(&img, size, size, &cfg).unwrap();
    assert_eq!(baseline.len(), passthrough.len());
    for (a, b) in baseline.iter().zip(passthrough.iter()) {
        assert!((a.x - b.x).abs() < 1e-5 && (a.y - b.y).abs() < 1e-5);
    }
}

#[test]
fn upscale_recovers_corner_in_low_res_tile() {
    // A 14x14 tile has 11x11 usable response region (r=5 ring leaves
    // a 5 px margin on each side). The corner at (6.5, 6.5) is right
    // at the edge of the usable region, detection is flaky. Upscaling
    // by 2x turns the 14x14 tile into 28x28 — ample margin for the
    // ring to support the corner.
    let size = 14u32;
    let img = quadrant_corner(size, 20, 220);

    let mut cfg = low_res_cfg();
    cfg.upscale = UpscaleConfig::fixed(2);

    let corners = detect_u8(&img, size, size, &cfg).unwrap();
    assert!(
        !corners.is_empty(),
        "expected upscale pipeline to find the low-res corner"
    );
    let best = corners
        .iter()
        .max_by(|a, b| a.response.partial_cmp(&b.response).unwrap())
        .unwrap();
    let expected = (size as f32) / 2.0 - 0.5;
    assert!(
        (best.x - expected).abs() < 1.0 && (best.y - expected).abs() < 1.0,
        "corner at ({}, {}) not within 1px of expected ({}, {})",
        best.x,
        best.y,
        expected,
        expected
    );
}

#[test]
fn upscale_returns_input_frame_coordinates() {
    // Detection on upscaled input must report coordinates in the
    // original input pixel frame. Compare a disabled run against an
    // upscaled run on a size where both succeed — the corner
    // locations should agree to within interpolation noise.
    let size = 32u32;
    let img = quadrant_corner(size, 20, 220);

    let cfg_off = low_res_cfg();
    let mut cfg_on = cfg_off;
    cfg_on.upscale = UpscaleConfig::fixed(2);

    let corners_off = detect_u8(&img, size, size, &cfg_off).unwrap();
    let corners_on = detect_u8(&img, size, size, &cfg_on).unwrap();
    assert!(!corners_off.is_empty());
    assert!(!corners_on.is_empty());

    let best_off = corners_off
        .iter()
        .max_by(|a, b| a.response.partial_cmp(&b.response).unwrap())
        .unwrap();
    let best_on = corners_on
        .iter()
        .max_by(|a, b| a.response.partial_cmp(&b.response).unwrap())
        .unwrap();
    // Tight tolerance: the inverse half-pixel-center mapping
    // must put the upscaled corner in
    // the same input-pixel frame as the disabled run. A naive `x /= k`
    // biases by (k − 1) / (2k) ≈ 0.25 px at k = 2, which this
    // assertion will reject.
    assert!(
        (best_off.x - best_on.x).abs() < 0.1 && (best_off.y - best_on.y).abs() < 0.1,
        "upscaled corner ({}, {}) differs from disabled ({}, {})",
        best_on.x,
        best_on.y,
        best_off.x,
        best_off.y
    );
}

#[test]
fn upscale_fixed_factor_one_returns_err() {
    // `UpscaleConfig::Fixed` with factor 1 is an invariant violation:
    // `UpscaleConfig::validate()` rejects it, and the detection
    // entrypoint must return Err instead of silently treating it as
    // disabled.
    let size = 32u32;
    let img = quadrant_corner(size, 20, 220);
    let mut cfg = low_res_cfg();
    cfg.upscale = UpscaleConfig::fixed(1);
    let result = detect_u8(&img, size, size, &cfg);
    assert!(
        matches!(result, Err(ChessError::Upscale(_))),
        "expected Err(ChessError::Upscale) for factor=1, got {:?}",
        result
    );
}

#[test]
fn upscale_fixed_factor_zero_returns_err() {
    let size = 32u32;
    let img = quadrant_corner(size, 20, 220);
    let mut cfg = low_res_cfg();
    cfg.upscale = UpscaleConfig::fixed(0);
    let result = detect_u8(&img, size, size, &cfg);
    assert!(
        matches!(result, Err(ChessError::Upscale(_))),
        "expected Err(ChessError::Upscale) for factor=0, got {:?}",
        result
    );
}

const BOARD_SIZE: usize = 200;

/// A rotated, lens-blurred, noisy board of `cell` px squares.
fn board(cell: f32) -> Vec<u8> {
    let lattice = Lattice::new(cell, (100.3, 99.6)).rotated(0.2);
    let mut img = optical_chessboard(BOARD_SIZE, &lattice, 0.8, 40, 200);
    add_gaussian_noise(&mut img, 2.0, 5);
    img
}

fn detect_board(img: &[u8], cfg: DetectorConfig) -> Vec<CornerDescriptor> {
    detect_u8(img, BOARD_SIZE as u32, BOARD_SIZE as u32, &cfg).unwrap()
}

fn saddle_point(edit: impl FnOnce(&mut SaddlePointConfig)) -> ImageRefiner {
    let mut cfg = SaddlePointConfig::default();
    edit(&mut cfg);
    ImageRefiner::SaddlePoint(cfg)
}

fn nearest(corners: &[CornerDescriptor], x: f32, y: f32) -> Option<(f32, &CornerDescriptor)> {
    corners
        .iter()
        .map(|c| ((c.x - x).hypot(c.y - y), c))
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

/// The image refiner fits the input's own pixels whatever the upscale
/// factor, so a corner has the position single-scale detection gives it (to
/// within the refiner's convergence tolerance), with or without a pyramid on
/// top. The orientation, fitted on the upscaled image, agrees too.
#[test]
fn image_refiner_reads_the_input_pixels() {
    let img = board(14.0);
    for base in [DetectorConfig::chess(), DetectorConfig::radon()] {
        let base = base.with_refiner(ImageRefiner::saddle_point());
        let expected = detect_board(&img, base);
        assert!(expected.len() > 100);
        for factor in [2, 3, 4] {
            for multiscale in [
                MultiscaleConfig::SingleScale,
                MultiscaleConfig::pyramid(2, 128, 3),
            ] {
                let cfg = base
                    .with_upscale(UpscaleConfig::Fixed(factor))
                    .with_multiscale(multiscale);
                let got = detect_board(&img, cfg);
                for e in &expected {
                    let (distance, c) = nearest(&got, e.x, e.y).unwrap();
                    assert!(
                        distance < 2e-3,
                        "x{factor} {multiscale:?}: ({}, {}) is {distance} px off",
                        e.x,
                        e.y
                    );
                    let (a, b) = (c.axes.unwrap(), e.axes.unwrap());
                    let delta = (a[0].angle - b[0].angle).sin().abs();
                    assert!(delta < 0.15, "axis off by {delta} rad");
                }
            }
        }
    }
}

/// A corner the image refiner rejects keeps the center of mass of the
/// upscaled response, mapped to the input: exactly the corner detected
/// without an image refiner.
#[test]
fn rejected_corners_keep_the_upscaled_center_of_mass() {
    let img = board(9.0);
    // Never accepts: every fit moves farther than 0 px.
    let rejecting = saddle_point(|c| c.max_offset = 0.0);
    for multiscale in [
        MultiscaleConfig::SingleScale,
        MultiscaleConfig::pyramid(2, 128, 3),
    ] {
        let cfg = DetectorConfig::chess()
            .with_upscale(UpscaleConfig::Fixed(2))
            .with_multiscale(multiscale);
        let plain = detect_board(&img, cfg);
        assert!(plain.len() > 200);
        assert!(detect_board(&img, cfg.with_refiner(rejecting)).is_empty());
        let kept = detect_board(
            &img,
            cfg.with_refiner(rejecting)
                .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass),
        );
        let bits = |corners: &[CornerDescriptor]| -> Vec<[u32; 3]> {
            corners
                .iter()
                .map(|c| [c.x, c.y, c.response].map(f32::to_bits))
                .collect()
        };
        assert_eq!(bits(&kept), bits(&plain), "{multiscale:?}");
    }
}

/// Upscaling reaches corners closer to the border than the ring allows at
/// the input's own resolution. A refiner window that would leave the input
/// there drops the corner, or leaves it to the center of mass.
#[test]
fn corners_near_the_border_respect_the_refiner_window() {
    // One corner every 20 px, the first 2.6 px from the left border.
    let lattice = Lattice::new(20.0, (2.6, 100.4));
    let img = optical_chessboard(BOARD_SIZE, &lattice, 0.8, 40, 200);
    let cfg = DetectorConfig::chess().with_upscale(UpscaleConfig::Fixed(4));
    let at_border = |cfg| {
        let corners = detect_board(&img, cfg);
        nearest(&corners, 2.6, 100.4)
            .filter(|(d, _)| *d < 0.3)
            .map(|(_, c)| *c)
    };
    assert!(at_border(cfg).is_some());
    let small = at_border(cfg.with_refiner(saddle_point(|c| c.radius = 2)));
    assert!(small.is_some(), "a 5x5 window fits");
    let large = cfg.with_refiner(saddle_point(|c| c.radius = 4));
    assert!(at_border(large).is_none(), "a 9x9 window does not");
    let keep = large.with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass);
    assert!(at_border(keep).is_some());
}

/// `merge_radius` is a distance in input pixels under every upscale factor.
#[test]
fn merge_radius_is_in_input_pixels() {
    let img = board(6.0);
    let count = |factor, merge_radius| {
        let mut cfg = DetectorConfig::chess().with_upscale(UpscaleConfig::Fixed(factor));
        cfg.merge_radius = merge_radius;
        detect_board(&img, cfg).len()
    };
    for factor in [2, 3] {
        let all = count(factor, 5.0);
        assert!(all > 500);
        assert!(count(factor, 7.0) < all, "x{factor}");
    }
}
