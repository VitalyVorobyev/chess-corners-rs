//! `ChessConfig::on_refiner_reject`: what a ChESS detection does with the
//! corners the image refiner rejects or does not converge on.
//!
//! `KeepCenterOfMass` must keep every corner the image refiner converged on
//! bit for bit, put every other corner at exactly the position the center of
//! mass alone gives it, and lose none of the `Drop` corners — single-scale,
//! and under a pyramid, whose seeds do not depend on the image refiner.
//!
//! The checks run with a propagated covariance: the saddle-point refiner
//! reports one only on a corner it converged on, which tells those apart.

// It covers the deprecated Radon detector and settings too.
#![allow(deprecated)]

use std::collections::HashSet;

use chess_corners::{
    CornerDescriptor, Detector, DetectorConfig, ImageRefiner, MultiscaleConfig, NoiseLevel,
    OnRefinerReject, Uncertainty,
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

/// Center of mass alone, saddle point under `Drop`, saddle point under
/// `KeepCenterOfMass`; all with a propagated covariance.
fn configs(base: DetectorConfig) -> [DetectorConfig; 3] {
    let base = base.with_uncertainty(Uncertainty::Propagated {
        noise: NoiseLevel::Known(1.0),
    });
    let saddle = base.with_refiner(ImageRefiner::saddle_point());
    let keep = saddle.with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass);
    [base, saddle, keep]
}

/// The `Drop` corners the image refiner converged on: those with a
/// covariance.
fn converged_keys(dropped: &[CornerDescriptor]) -> HashSet<[u32; 2]> {
    dropped
        .iter()
        .filter(|c| c.position_covariance.is_some())
        .map(key)
        .collect()
}

/// Checks one image; returns how many corners the center of mass localized.
fn check(img: &image::GrayImage, base: DetectorConfig, name: &str) -> usize {
    let [com_cfg, drop_cfg, keep_cfg] = configs(base);
    let com = detect(img, com_cfg);
    let dropped = detect(img, drop_cfg);
    let kept = detect(img, keep_cfg);

    // Every corner the image refiner converged on is unchanged.
    let converged = converged_keys(&dropped);
    let kept_keys: HashSet<[u32; 2]> = kept.iter().map(key).collect();
    for k in &converged {
        assert!(kept_keys.contains(k), "{name}: refined corner moved");
    }
    // Every other corner sits exactly where the center of mass puts it, or,
    // where the center of mass cannot localize it, where `Drop` leaves it.
    let dropped_keys: HashSet<[u32; 2]> = dropped.iter().map(key).collect();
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
    for multiscale in [
        MultiscaleConfig::SingleScale,
        MultiscaleConfig::pyramid(3, 128, 3),
    ] {
        let base = DetectorConfig::chess().with_multiscale(multiscale);
        let localized: usize = ["small.png", "mid.png", "large.png"]
            .map(|name| check(&load(name), base, name))
            .iter()
            .sum();
        // The test images include peaks the saddle-point refiner rejects or
        // does not converge on; otherwise this test would not exercise the
        // fallback.
        assert!(localized > 0, "{multiscale:?}: no fallback corner");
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

    // Without merging, one corner per peak.
    let at = |threshold| {
        let base = DetectorConfig::chess()
            .with_threshold(threshold)
            .with_merge_radius(0.0);
        configs(base).map(|cfg| detect(&img, cfg))
    };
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
    assert_eq!(kept.len(), com.len());
    let noise = false_corners(&kept);
    assert_eq!(noise, false_corners(&com));
    // `Drop` leaves noise too: the refiner is no noise filter.
    assert!(false_corners(&dropped) * 10 > noise, "{}", dropped.len());

    let [_, _, kept] = at(60.0);
    assert_all_found(&kept, "threshold 60");
    let left = false_corners(&kept);
    assert!(noise > 100 && left * 10 < noise, "{noise} -> {left}");
}

#[test]
fn the_default_serializes_as_an_absent_key() {
    let json = serde_json::to_value(DetectorConfig::chess()).expect("serialize");
    assert!(json["strategy"]["chess"].get("on_refiner_reject").is_none());
    let keep = DetectorConfig::chess()
        .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass);
    let json = serde_json::to_value(keep).expect("serialize");
    assert_eq!(
        json["strategy"]["chess"]["on_refiner_reject"],
        "keep_center_of_mass"
    );
    let back: DetectorConfig = serde_json::from_value(json).expect("deserialize");
    assert_eq!(back, keep);
}

#[test]
fn drop_is_the_default_and_the_option_is_ignored_without_an_image_refiner() {
    assert_eq!(
        chess_corners::ChessConfig::default().on_refiner_reject,
        OnRefinerReject::Drop
    );
    let img = load("mid.png");
    let plain = detect(&img, DetectorConfig::chess());
    let keep_without_refiner = detect(
        &img,
        DetectorConfig::chess()
            .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass),
    );
    assert_eq!(
        plain.iter().map(key).collect::<Vec<_>>(),
        keep_without_refiner.iter().map(key).collect::<Vec<_>>()
    );
}

#[test]
fn kept_corners_carry_the_center_of_mass_covariance() {
    let img = load("mid.png");
    let [com_cfg, drop_cfg, keep_cfg] = configs(DetectorConfig::chess());
    let com = detect(&img, com_cfg);
    let dropped = detect(&img, drop_cfg);
    let kept = detect(&img, keep_cfg);
    let dropped_keys: HashSet<[u32; 2]> = dropped.iter().map(key).collect();
    for c in kept.iter().filter(|c| !dropped_keys.contains(&key(c))) {
        let twin = com
            .iter()
            .find(|m| key(m) == key(c))
            .expect("a center-of-mass twin");
        assert_eq!(c.position_covariance, twin.position_covariance);
        assert!(c.position_covariance.is_some());
    }
}
