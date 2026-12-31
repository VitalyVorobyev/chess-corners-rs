//! Inputs at the edge of the supported range: images too small for a
//! pyramid or for one detector support, and ROIs far outside the image.

// It covers the deprecated Radon detector and settings too.
#![allow(deprecated)]

use std::path::PathBuf;

use chess_corners::diagnostics::chess_response_u8;
use chess_corners::{
    CornerDescriptor, Detector, DetectorConfig, ImageRefiner, MultiscaleConfig, Roi, Uncertainty,
    UpscaleConfig,
};
use chess_corners_testutil::aa_chessboard;
use image::GrayImage;

fn presets() -> [(&'static str, DetectorConfig); 6] {
    [
        ("fast", DetectorConfig::fast()),
        ("balanced", DetectorConfig::balanced()),
        ("thorough", DetectorConfig::thorough()),
        ("chess", DetectorConfig::chess()),
        ("radon", DetectorConfig::radon()),
        ("radon_multiscale", DetectorConfig::radon_multiscale()),
    ]
}

fn bits(corners: &[CornerDescriptor]) -> Vec<[u32; 3]> {
    corners
        .iter()
        .map(|c| [c.x, c.y, c.response].map(f32::to_bits))
        .collect()
}

/// A 125-row strip of a public test image: its short side is below the
/// presets' `min_size` of 128.
fn strip() -> GrayImage {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testimages/mid.png");
    let img = image::open(path).expect("test image").to_luma8();
    image::imageops::crop_imm(&img, 0, 200, img.width(), 125).to_image()
}

/// An image too small for the requested pyramid is detected at full
/// resolution, exactly as the single-scale preset does.
#[test]
fn multiscale_on_a_short_image_equals_single_scale() {
    let img = strip();
    for (single, multi) in [
        (DetectorConfig::balanced(), DetectorConfig::fast()),
        (
            DetectorConfig::chess(),
            DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default()),
        ),
        (DetectorConfig::radon(), DetectorConfig::radon_multiscale()),
    ] {
        let expected = Detector::new(single).unwrap().detect(&img).unwrap();
        assert!(!expected.is_empty());
        let got = Detector::new(multi).unwrap().detect(&img).unwrap();
        assert_eq!(bits(&got), bits(&expected));
    }
}

/// An image smaller than the detector's support has no corners; it is not
/// an error.
#[test]
fn tiny_images_have_no_corners() {
    for (name, preset) in presets() {
        for cfg in [
            preset,
            preset
                .with_refiner(ImageRefiner::saddle_point())
                .with_uncertainty(Uncertainty::Propagated {
                    noise: chess_corners::NoiseLevel::Estimate,
                }),
            preset.with_upscale(UpscaleConfig::Fixed(2)),
        ] {
            let mut det = Detector::new(cfg).unwrap();
            for (w, h) in [
                (0u32, 0u32),
                (0, 64),
                (64, 0),
                (1, 1),
                (4, 4),
                (4, 200),
                (200, 4),
            ] {
                let img: Vec<u8> = (0..w * h).map(|i| (i * 37 % 251) as u8).collect();
                let corners = det.detect_u8(&img, w, h).unwrap();
                assert!(corners.is_empty(), "{name} {w}x{h}");
                let roi = Roi::new(0, 0, 8, 8).unwrap();
                let corners = det.detect_u8_roi(&img, w, h, roi).unwrap();
                assert!(corners.is_empty(), "{name} ROI {w}x{h}");
                let (wide, high) = (w as usize, h as usize);
                let map = chess_response_u8(&img, wide, high, &cfg.chess_params());
                assert!(map.data().iter().all(|&v| v == 0.0), "{name} {w}x{h}");
                let report = det.diagnostics().report_u8(&img, w, h).unwrap();
                assert_eq!(report.corners, 0, "{name} {w}x{h}");
                det.diagnostics().response_map_u8(&img, w, h).unwrap();
            }
            // Narrower than the ring, long enough for whole rayon rows.
            let img: Vec<u8> = (0..800).map(|i| (i * 37 % 251) as u8).collect();
            det.detect_u8(&img, 8, 100).unwrap();
            det.detect_u8(&img, 100, 8).unwrap();
        }
        // Large enough to detect on once upscaled, while a refiner window
        // still leaves the input.
        let cfg = preset
            .with_upscale(UpscaleConfig::Fixed(4))
            .with_refiner(ImageRefiner::saddle_point());
        for (w, h) in [(1u32, 1u32), (4, 4), (4, 200), (8, 100)] {
            let img: Vec<u8> = (0..w * h).map(|i| (i * 37 % 251) as u8).collect();
            Detector::new(cfg).unwrap().detect_u8(&img, w, h).unwrap();
        }
    }
}

/// A refinement radius that covers the image, whatever its magnitude, makes
/// every seed search the whole image: the result is the single-scale one.
#[test]
fn huge_refinement_radius_searches_the_whole_image() {
    const SIDE: usize = 256;
    let img = aa_chessboard(SIDE, 40, (0.35, 0.7), 20, 220);
    let detect = |cfg| {
        Detector::new(cfg)
            .unwrap()
            .detect_u8(&img, SIDE as u32, SIDE as u32)
            .unwrap()
    };
    let sorted = |corners: &[CornerDescriptor]| {
        let mut bits = bits(corners);
        bits.sort_unstable();
        bits
    };
    let expected = detect(DetectorConfig::chess());
    assert!(expected.len() > 20);
    for radius in [SIDE as u32, i32::MAX as u32, u32::MAX] {
        let cfg =
            DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid(2, 128, radius));
        assert_eq!(sorted(&detect(cfg)), sorted(&expected), "{radius}");
    }
}

/// ROI bounds are clamped to the image whatever their magnitude.
#[test]
fn roi_bounds_beyond_i32_are_clamped() {
    const SIDE: usize = 100;
    let img = aa_chessboard(SIDE, 12, (0.35, 0.7), 20, 220);
    for (name, cfg) in presets() {
        let mut det = Detector::new(cfg).unwrap();
        let mut detect = |x0, y0, x1, y1| {
            let roi = Roi::new(x0, y0, x1, y1).unwrap();
            det.detect_u8_roi(&img, SIDE as u32, SIDE as u32, roi)
                .unwrap()
        };
        let full = detect(0, 0, SIDE, SIDE);
        assert!(!full.is_empty(), "{name}");
        let max = usize::MAX;
        for (x1, y1) in [(max, max), (max, SIDE), (SIDE, 1 << 31)] {
            assert_eq!(bits(&detect(0, 0, x1, y1)), bits(&full), "{name} {x1}x{y1}");
        }
        assert!(detect(1 << 31, 0, max, SIDE).is_empty(), "{name}");
        #[cfg(target_pointer_width = "64")]
        for start in [1usize << 32, (1 << 32) + 20] {
            assert!(detect(start, 0, max, SIDE).is_empty(), "{name}");
            assert!(detect(0, start, SIDE, max).is_empty(), "{name}");
        }
    }
}
