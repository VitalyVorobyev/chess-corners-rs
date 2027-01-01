//! `SaddlePoint::on_reject`: what the detector does with the
//! corners the image refiner rejects or does not converge on.
//!
//! `KeepCenterOfMass` must keep every corner the image refiner converged on
//! bit for bit, put every other corner at exactly the position the center of
//! mass alone gives it, and lose none of the `Drop` corners — at full
//! and at half scale, whose seeds do not depend on the image refiner.
//!
//! Which corners the image refiner converged on comes from the refinement
//! stage of the core crate, run on the whole image.

use std::collections::HashSet;

use chess_corners::{
    CornerDescriptor, Detector, DetectorConfig, OnReject, SaddlePoint, SearchScale,
};
use chess_corners_core::{
    chess_response_u8, detect_peaks_from_response_with_refine_radius, refine_corners_on_image,
    ImageView, SaddlePointRefiner,
};
use chess_corners_testutil::{add_gaussian_noise, optical_chessboard, Lattice};

fn load(name: &str) -> image::GrayImage {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testimages")
        .join(name);
    image::open(&path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_luma8()
}

fn detect(img: &image::GrayImage, cfg: DetectorConfig) -> Vec<CornerDescriptor> {
    Detector::new(cfg)
        .expect("valid config")
        .detect(img)
        .expect("detection runs")
}

fn key(c: &CornerDescriptor) -> [u32; 2] {
    [c.x.to_bits(), c.y.to_bits()]
}

const RADIUS: i32 = 2;

/// Center of mass alone, saddle point under `Drop`, saddle point under
/// `KeepCenterOfMass`.
fn configs(threshold: f32, scale: SearchScale) -> [DetectorConfig; 3] {
    let base = DetectorConfig::balanced()
        .with_threshold(threshold)
        .with_scale(scale);
    let refiner = SaddlePoint::new(RADIUS);
    [
        base.without_refiner(),
        base.with_refiner(refiner),
        base.with_refiner(refiner.with_on_reject(OnReject::KeepCenterOfMass)),
    ]
}

/// The positions of the peaks of `img` the image refiner converges on.
fn converged_keys(img: &image::GrayImage, cfg: DetectorConfig) -> HashSet<[u32; 2]> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let response = chess_response_u8(img, w, h);
    let peaks = detect_peaks_from_response_with_refine_radius(&response, cfg.threshold, 0);
    let view = ImageView::from_u8_slice(w, h, img).expect("size matches");
    let mut refiner = SaddlePointRefiner::new(RADIUS);
    refine_corners_on_image(peaks, Some(view), None, &mut refiner)
        .iter()
        .filter(|c| !c.at_fallback_position())
        .map(|c| [c.x.to_bits(), c.y.to_bits()])
        .collect()
}

/// Checks one image; returns how many corners the center of mass localized.
fn check(img: &image::GrayImage, scale: SearchScale, name: &str) -> usize {
    let [com_cfg, drop_cfg, keep_cfg] = configs(30.0, scale);
    let com = detect(img, com_cfg);
    let dropped = detect(img, drop_cfg);
    let kept = detect(img, keep_cfg);

    // Every corner the image refiner converged on is unchanged.
    let converged = converged_keys(img, drop_cfg);
    let dropped_keys: HashSet<[u32; 2]> = dropped.iter().map(key).collect();
    let kept_keys: HashSet<[u32; 2]> = kept.iter().map(key).collect();
    let mut refined = 0;
    for k in dropped_keys.intersection(&converged) {
        assert!(kept_keys.contains(k), "{name}: refined corner moved");
        refined += 1;
    }
    assert!(refined * 2 > dropped.len(), "{name}: {refined} refined");
    // Every other corner sits exactly where the center of mass puts it, or,
    // where the center of mass cannot localize it, where `Drop` leaves it.
    let com_keys: HashSet<[u32; 2]> = com.iter().map(key).collect();
    let mut localized = 0;
    for c in kept.iter().filter(|c| !converged.contains(&key(c))) {
        if com_keys.contains(&key(c)) {
            localized += 1;
        } else {
            assert!(
                dropped_keys.contains(&key(c)),
                "{name}: kept corner ({}, {}) is not a center-of-mass position",
                c.x,
                c.y
            );
        }
    }
    // No corner is lost.
    assert!(kept.len() >= dropped.len(), "{name}");
    localized
}

#[test]
fn keep_center_of_mass_localizes_the_unrefined_corners_and_changes_nothing_else() {
    for scale in [SearchScale::Full, SearchScale::Half] {
        let localized: usize = ["small.png", "mid.png", "large.png"]
            .map(|name| check(&load(name), scale, name))
            .iter()
            .sum();
        // The test images include peaks the saddle-point refiner rejects or
        // does not converge on; otherwise this test would not exercise the
        // fallback.
        assert!(localized > 0, "{scale:?}: no fallback corner");
    }
}

/// On a noisy board with a low threshold, `KeepCenterOfMass` returns the
/// peaks a detection without an image refiner returns, noise included: it
/// adds no false corner and moves no true one away. A higher threshold, not
/// the refiner, removes the noise.
#[test]
fn keep_center_of_mass_keeps_noise_peaks_that_a_higher_threshold_removes() {
    const SIZE: usize = 512;
    let lattice = Lattice::new(48.0, (250.3, 260.6)).rotated(0.3);
    let mut pixels = optical_chessboard(SIZE, &lattice, 1.0, 40, 240);
    add_gaussian_noise(&mut pixels, 10.0, 161);
    let img = image::GrayImage::from_raw(SIZE as u32, SIZE as u32, pixels).expect("size matches");
    let truth = lattice.corners_within(SIZE, 16.0);

    let at = |threshold| configs(threshold, SearchScale::Full).map(|cfg| detect(&img, cfg));
    let distance = |c: &CornerDescriptor, t: &(f32, f32)| (c.x - t.0).hypot(c.y - t.1);
    let false_corners = |corners: &[CornerDescriptor]| {
        let near = |c: &&CornerDescriptor| {
            let (x, y) = lattice.nearest_corner(c.x, c.y);
            distance(c, &(x, y)) > 3.0
        };
        corners.iter().filter(near).count()
    };
    let assert_all_found = |corners: &[CornerDescriptor], what: &str| {
        for t in &truth {
            assert!(
                corners.iter().any(|c| distance(c, t) < 0.5),
                "{what}: no corner at {t:?}"
            );
        }
    };

    let [com, dropped, kept] = at(15.0);
    assert_all_found(&kept, "threshold 15");
    let noise = false_corners(&kept);
    // Equal but for the corners merged because their positions are close.
    assert!(noise.abs_diff(false_corners(&com)) * 100 <= noise);
    // `Drop` leaves noise too: the refiner is no noise filter.
    assert!(false_corners(&dropped) * 10 > noise, "{}", dropped.len());

    let [_, _, kept] = at(60.0);
    assert_all_found(&kept, "threshold 60");
    let left = false_corners(&kept);
    assert!(noise > 100 && left * 10 < noise, "{noise} -> {left}");
}
