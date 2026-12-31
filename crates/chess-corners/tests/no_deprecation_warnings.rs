//! A config made from a preset and the settings that stay compiles without a
//! deprecation warning: the `deny` below turns one into an error.
#![deny(deprecated)]

use chess_corners::{
    ChessConfig, CornerDescriptor, DetectionStrategy, Detector, DetectorConfig, ImageRefiner,
    MultiscaleConfig, OnRefinerReject, OrientationMethod, SaddlePointConfig, UpscaleConfig,
};

fn saddle_point(radius: i32) -> ImageRefiner {
    let mut window = SaddlePointConfig::default();
    window.radius = radius;
    ImageRefiner::SaddlePoint(window)
}

#[test]
fn settings_that_stay_do_not_warn() {
    let configs = [
        DetectorConfig::default(),
        DetectorConfig::fast(),
        DetectorConfig::balanced().with_threshold(100.0),
        DetectorConfig::chess().with_orientation_method(OrientationMethod::DiskFit),
        DetectorConfig::fast()
            .with_multiscale(MultiscaleConfig::SingleScale)
            .without_orientation(),
        DetectorConfig::balanced().without_refiner(),
        DetectorConfig::thorough()
            .with_upscale(UpscaleConfig::Fixed(4))
            .with_refiner(saddle_point(1))
            .with_chess(|c| c.on_refiner_reject = OnRefinerReject::Drop),
    ];
    let img: Vec<u8> = (0..128 * 128)
        .map(|i| {
            if (i / 128 / 16 + i % 128 / 16) % 2 == 0 {
                255
            } else {
                0
            }
        })
        .collect();
    for config in configs {
        let mut detector = Detector::new(config).expect("a valid config");
        let corners: Vec<CornerDescriptor> = detector.detect_u8(&img, 128, 128).unwrap();
        assert!(!corners.is_empty());
        let report = detector.diagnostics().report_u8(&img, 128, 128).unwrap();
        assert_eq!(report.corners, corners.len());
        assert!(report.to_string().contains("corners"));
    }
}

/// So do assignments to the fields, reading them, and the way back from JSON.
#[test]
fn fields_that_stay_do_not_warn() {
    let mut config = DetectorConfig::balanced();
    config.threshold = 30.0;
    config.upscale = UpscaleConfig::Fixed(2);
    config.multiscale = DetectorConfig::fast().multiscale;
    config.refiner = Some(saddle_point(2));
    config.orientation_method = None;
    let mut chess = ChessConfig::default();
    chess.on_refiner_reject = OnRefinerReject::KeepCenterOfMass;
    config.strategy = DetectionStrategy::Chess(chess);

    let json = serde_json::to_string(&config).unwrap();
    assert_eq!(
        serde_json::from_str::<DetectorConfig>(&json).unwrap(),
        config
    );
    assert!(matches!(
        config.multiscale,
        MultiscaleConfig::Pyramid { .. }
    ));
}
