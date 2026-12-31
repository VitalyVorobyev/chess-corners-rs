//! The detection report and the searched response map describe the detection
//! that `detect` runs.

// It covers the deprecated Radon detector and settings too.
#![allow(deprecated)]

use chess_corners::diagnostics::{DetectionReport, SearchReport};
use chess_corners::{
    Detector, DetectorConfig, ImageRefiner, MultiscaleConfig, OnRefinerReject, UpscaleConfig,
};
use chess_corners_testutil::aa_chessboard;
use image::{GrayImage, Luma};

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

fn test_image(name: &str) -> GrayImage {
    let path = format!("{}/../../testimages/{name}.png", env!("CARGO_MANIFEST_DIR"));
    image::open(path).expect("test image").to_luma8()
}

fn board(side: usize, cell: usize) -> GrayImage {
    let pixels = aa_chessboard(side, cell, (0.35, 0.7), 20, 220);
    GrayImage::from_raw(side as u32, side as u32, pixels).unwrap()
}

/// The report of `cfg` on `img`, checked against the detection, against
/// itself and against the response map.
fn checked_report(case: &str, cfg: DetectorConfig, img: &GrayImage) -> DetectionReport {
    let mut detector = Detector::new(cfg).unwrap();
    let report = detector.diagnostics().report(img).unwrap();
    assert_eq!(
        report.corners,
        detector.detect(img).unwrap().len(),
        "{case}"
    );

    let accounted = |s: &SearchReport| {
        let removed = s.removed_isolated
            + s.removed_not_saddle
            + s.removed_by_refiner
            + s.removed_below_frame_threshold;
        assert_eq!(s.candidates, removed + s.found, "{case}: {s:?}");
        assert!(s.at_fallback_position <= s.found, "{case}: {s:?}");
        if s.candidates > 0 {
            assert!(s.strongest_response > s.threshold, "{case}: {s:?}");
        }
    };
    accounted(&report.search);
    if let Some(windows) = &report.window_search {
        accounted(windows);
    }
    let last = report.window_search.as_ref().unwrap_or(&report.search);
    assert_eq!(
        report.corners,
        last.found - report.merged_duplicates,
        "{case}"
    );

    let response = detector.diagnostics().response_map(img).unwrap();
    let search = &report.search;
    let (width, height) = (response.map.width(), response.map.height());
    assert_eq!((width, height), (search.width, search.height), "{case}");
    assert_eq!(response.scale, search.scale, "{case}");
    let strongest = response.map.data().iter().copied().fold(0.0, f32::max);
    assert_eq!(strongest, search.strongest_response, "{case}");
    report
}

#[test]
fn every_preset_accounts_for_every_candidate() {
    let mut images = vec![
        ("empty", GrayImage::new(0, 0)),
        ("tiny", GrayImage::from_pixel(4, 4, Luma([90]))),
        ("blank", GrayImage::from_pixel(320, 300, Luma([128]))),
    ];
    for name in ["small", "mid", "large"] {
        images.push((name, test_image(name)));
    }
    // In parallel, because Radon is slow in an unoptimized build.
    std::thread::scope(|threads| {
        for (name, img) in &images {
            let photo = img.width() > 320;
            for (preset, cfg) in presets() {
                threads.spawn(move || {
                    let report = checked_report(&format!("{preset} on {name}"), cfg, img);
                    assert_eq!(report.corners > 0, photo, "{preset} on {name}");
                });
            }
        }
    });
    // Settings no preset has.
    for (case, cfg) in [
        (
            "three levels",
            DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default()),
        ),
        (
            "upscaled pyramid",
            DetectorConfig::fast().with_upscale(UpscaleConfig::Fixed(2)),
        ),
        (
            "upscaled Radon",
            DetectorConfig::radon().with_upscale(UpscaleConfig::Fixed(2)),
        ),
        (
            "Radon without a refiner",
            DetectorConfig::radon_multiscale().without_refiner(),
        ),
        ("no merging", DetectorConfig::fast().with_merge_radius(0.0)),
    ] {
        checked_report(case, cfg, &images[4].1);
    }
}

/// The response around a detected corner is centred on it once it is mapped to
/// the input, at every scale a config can search.
#[test]
fn response_map_positions_map_to_the_input() {
    let img = board(280, 28);
    let upscaled = |cfg: DetectorConfig| cfg.with_upscale(UpscaleConfig::Fixed(2));
    for (cfg, scale, origin) in [
        (DetectorConfig::fast(), 0.5, 0.5),
        (DetectorConfig::balanced(), 1.0, 0.0),
        (DetectorConfig::thorough(), 2.0, -0.25),
        (DetectorConfig::radon(), 2.0, 0.0),
        (DetectorConfig::radon_multiscale(), 1.0, 0.5),
        (upscaled(DetectorConfig::radon()), 4.0, -0.25),
        (upscaled(DetectorConfig::fast()), 1.0, 0.0),
    ] {
        let mut detector = Detector::new(cfg).unwrap();
        let response = detector.diagnostics().response_map(&img).unwrap();
        assert_eq!((response.scale, response.origin), (scale, origin));
        let mut corners = detector.detect(&img).unwrap();
        corners.retain(|c| [c.x, c.y].iter().all(|v| (10.0..270.0).contains(v)));
        // Averaged over the corners, the centroid of the response around each
        // of them is on the corner; a wrong frame is off by 0.25 px or more.
        let mut shift = [0.0; 2];
        for c in &corners {
            let reach = (4.0 * scale) as i32;
            let [x, y] = [c.x, c.y].map(|v| ((v - response.origin) * scale).round() as i32);
            let near = (-reach..=reach).flat_map(|dy| (-reach..=reach).map(move |dx| [dx, dy]));
            let mut sums = [0.0f64; 3];
            for [dx, dy] in near {
                let (px, py) = ((x + dx) as usize, (y + dy) as usize);
                let w = f64::from(response.map.at(px, py).max(0.0)).powi(2);
                let [ix, iy] = response.to_input([px as f32, py as f32]);
                sums[0] += w;
                sums[1] += w * f64::from(ix - c.x);
                sums[2] += w * f64::from(iy - c.y);
            }
            shift[0] += sums[1] / sums[0] / corners.len() as f64;
            shift[1] += sums[2] / sums[0] / corners.len() as f64;
        }
        assert!(corners.len() > 40, "{scale}: {}", corners.len());
        assert!(
            shift.iter().all(|s| s.abs() < 0.15),
            "scale {scale}: the map is shifted by {shift:?} px"
        );
    }
}

/// Each stage is the one that reports what it drops.
#[test]
fn the_stage_that_drops_corners_reports_them() {
    let img = test_image("mid");
    let report = |cfg| checked_report("mid", cfg, &img);

    let high = report(DetectorConfig::balanced().with_threshold(1e6));
    assert_eq!((high.corners, high.search.candidates), (0, 0));
    assert!(high.search.strongest_response > 100.0);

    let base = report(DetectorConfig::balanced());
    let strict = report(DetectorConfig::balanced().with_detection(|d| d.min_cluster_size = 12));
    assert_eq!(strict.search.candidates, base.search.candidates);
    assert!(strict.search.removed_isolated > base.search.removed_isolated);

    let unrefined = report(DetectorConfig::chess());
    assert_eq!(unrefined.search.at_fallback_position, 0);
    let kept = report(
        DetectorConfig::chess()
            .with_refiner(ImageRefiner::saddle_point())
            .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass),
    );
    let dropped = report(DetectorConfig::chess().with_refiner(ImageRefiner::saddle_point()));
    assert!(dropped.search.removed_by_refiner > kept.search.removed_by_refiner);
    assert!(kept.search.at_fallback_position > 0);

    let merged = report(DetectorConfig::balanced().with_merge_radius(200.0));
    assert!(merged.merged_duplicates > base.merged_duplicates);

    let fast = report(DetectorConfig::fast());
    assert_eq!(fast.search.scale, 0.5);
    assert_eq!(fast.window_search.unwrap().scale, 1.0);
}

/// The stages only Radon has: its saddle test, and the threshold of the frame
/// on what the windows of a pyramid found.
#[test]
fn radon_stages_report_what_they_drop() {
    let img = test_image("small");
    let report = checked_report("small", DetectorConfig::radon_multiscale(), &img);
    assert!(report.search.removed_not_saddle > 0, "{report}");
    assert_eq!(report.search.removed_below_frame_threshold, 0);
    let windows = report.window_search.unwrap();
    assert!(windows.removed_below_frame_threshold > 0, "{windows}");
}
