use chess_corners_core::{
    CenterOfMassConfig, OrientationMethod, PeakFitMode, RadonDetectorParams, SaddlePointConfig,
};

use crate::upscale::UpscaleConfig;
use crate::{ChessError, Detector};

#[allow(deprecated)]
use super::{
    ChessConfig, ChessRing, DetectionStrategy, DetectorConfig, ImageRefiner, MultiscaleConfig,
    NoiseLevel, OnRefinerReject, RadonConfig, Uncertainty,
};

/// Every preset, under the name of its constructor.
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

fn saddle_point(radius: i32) -> Option<ImageRefiner> {
    let mut config = SaddlePointConfig::default();
    config.radius = radius;
    Some(ImageRefiner::SaddlePoint(config))
}

fn assert_strategy_chess(cfg: &DetectorConfig) -> &ChessConfig {
    match &cfg.strategy {
        DetectionStrategy::Chess(c) => c,
        other => panic!("expected ChESS strategy, got {other:?}"),
    }
}

fn assert_strategy_radon(cfg: &DetectorConfig) -> &RadonConfig {
    match &cfg.strategy {
        DetectionStrategy::Radon(r) => r,
        other => panic!("expected Radon strategy, got {other:?}"),
    }
}

/// Each level is the ChESS preset plus exactly these fields.
#[test]
fn levels_differ_from_chess_only_in_the_fields_they_name() {
    let chess = DetectorConfig::chess();
    assert_eq!(
        DetectorConfig::fast(),
        DetectorConfig {
            multiscale: MultiscaleConfig::pyramid(2, 128, 3),
            refiner: saddle_point(3),
            threshold: 60.0,
            ..chess
        }
    );
    assert_eq!(
        DetectorConfig::balanced(),
        DetectorConfig {
            refiner: saddle_point(3),
            threshold: 60.0,
            ..chess
        }
    );
    assert_eq!(
        DetectorConfig::thorough(),
        DetectorConfig {
            strategy: DetectionStrategy::Chess(ChessConfig {
                on_refiner_reject: OnRefinerReject::KeepCenterOfMass,
                ..ChessConfig::default()
            }),
            upscale: UpscaleConfig::Fixed(2),
            refiner: saddle_point(2),
            ..chess
        }
    );
}

#[test]
fn default_is_balanced() {
    assert_eq!(DetectorConfig::default(), DetectorConfig::balanced());
    assert_eq!(
        *Detector::with_default().config(),
        DetectorConfig::balanced()
    );
}

#[test]
#[allow(deprecated)]
fn deprecated_chess_multiscale_is_the_config_its_note_names() {
    assert_eq!(
        DetectorConfig::chess_multiscale(),
        DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default())
    );
}

#[test]
fn chess_is_single_scale_without_an_image_refiner() {
    let cfg = DetectorConfig::chess();
    let chess = assert_strategy_chess(&cfg);
    assert_eq!(chess.ring, ChessRing::Canonical);
    assert_eq!(chess.center_of_mass, CenterOfMassConfig::default());
    assert_eq!(cfg.refiner, None);
    assert_eq!(cfg.detection.nms_radius, 2);
    assert_eq!(cfg.detection.min_cluster_size, 2);
    assert_eq!(cfg.multiscale, MultiscaleConfig::SingleScale);
    assert_eq!(cfg.upscale, UpscaleConfig::Disabled);
    assert_eq!(cfg.threshold, 30.0);
    assert_eq!(cfg.merge_radius, 3.0);
    assert!(cfg.coarse_to_fine_params().is_none());

    let params = cfg.chess_params();
    assert!(!params.use_radius10);
    assert_eq!(params.threshold, 30.0);
    assert_eq!(params.nms_radius, 2);
    assert_eq!(params.min_cluster_size, 2);
    assert_eq!(params.center_of_mass, CenterOfMassConfig::default());
}

#[test]
fn chess_threshold_lowers_to_absolute_floor() {
    let cfg = DetectorConfig {
        threshold: 7.5,
        ..DetectorConfig::chess()
    };
    let params = cfg.chess_params();
    assert_eq!(params.threshold, 7.5);
}

#[test]
fn radon_threshold_lowers_to_relative_fraction() {
    let cfg = DetectorConfig {
        threshold: 0.15,
        ..DetectorConfig::radon()
    };
    let params = cfg.radon_detector_params();
    assert!((params.threshold_rel - 0.15).abs() < f32::EPSILON);
}

#[test]
fn pyramid_default_lowers_to_three_levels() {
    let cfg = DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default());
    let MultiscaleConfig::Pyramid {
        levels,
        min_size,
        refinement_radius,
    } = cfg.multiscale
    else {
        panic!("pyramid_default must be a pyramid");
    };
    assert_eq!(levels, 3);
    assert_eq!(min_size, 128);
    assert_eq!(refinement_radius, 3);

    let cf = cfg
        .coarse_to_fine_params()
        .expect("a pyramid config must produce CoarseToFineParams");
    assert_eq!(cf.pyramid.num_levels, 3);
    assert_eq!(cf.pyramid.min_size, 128);
    assert_eq!(cf.refinement_radius, 3);
}

#[test]
fn radon_preset_uses_radon_config_and_relative_threshold() {
    let cfg = DetectorConfig::radon();
    let radon = assert_strategy_radon(&cfg);
    assert_eq!(radon.ray_radius, 4);
    assert_eq!(radon.image_upsample, 2);
    assert_eq!(radon.response_blur_radius, 1);
    assert_eq!(radon.peak_fit, PeakFitMode::Gaussian);
    assert_eq!(cfg.detection.nms_radius, 4);
    assert_eq!(cfg.detection.min_cluster_size, 2);
    assert_eq!(cfg.threshold, RadonDetectorParams::DEFAULT_THRESHOLD_REL);
    assert_eq!(cfg.multiscale, MultiscaleConfig::SingleScale);
    assert_eq!(cfg.refiner, Some(ImageRefiner::saddle_point()));
    assert!(cfg.coarse_to_fine_params().is_none());

    let radon_params = cfg.radon_detector_params();
    assert_eq!(radon_params.ray_radius, 4);
    assert_eq!(radon_params.image_upsample, 2);
    assert_eq!(radon_params.nms_radius, 4);
    assert_eq!(radon_params.min_cluster_size, 2);
    assert!(
        (radon_params.threshold_rel - RadonDetectorParams::DEFAULT_THRESHOLD_REL).abs()
            < f32::EPSILON
    );
}

#[test]
fn radon_multiscale_preset_carries_pyramid_params() {
    let cfg = DetectorConfig::radon_multiscale();
    assert_strategy_radon(&cfg);
    assert_eq!(cfg.refiner, Some(ImageRefiner::saddle_point()));
    assert_eq!(cfg.threshold, RadonDetectorParams::DEFAULT_THRESHOLD_REL);
    let MultiscaleConfig::Pyramid {
        levels,
        min_size,
        refinement_radius,
    } = cfg.multiscale
    else {
        panic!("radon_multiscale preset must carry Pyramid params");
    };
    assert_eq!(levels, 2);
    assert_eq!(min_size, 128);
    assert_eq!(refinement_radius, 3);

    let cf = cfg
        .coarse_to_fine_params()
        .expect("radon_multiscale config must produce CoarseToFineParams");
    assert_eq!(cf.pyramid.num_levels, 2);
    assert_eq!(cf.pyramid.min_size, 128);
    assert_eq!(cf.refinement_radius, 3);
}

#[test]
fn broad_ring_and_center_of_mass_propagate_to_params() {
    // `CenterOfMassConfig` is `#[non_exhaustive]`; build via `Default`
    // and set the field under test.
    let mut com = CenterOfMassConfig::default();
    com.radius = 3;
    let cfg = DetectorConfig {
        strategy: DetectionStrategy::Chess(ChessConfig {
            ring: ChessRing::Broad,
            center_of_mass: com,
            ..ChessConfig::default()
        }),
        ..DetectorConfig::chess()
    };

    let params = cfg.chess_params();
    assert!(params.use_radius10);
    assert_eq!(params.center_of_mass, com);
}

#[test]
fn presets_round_trip_through_serde() {
    for (name, preset) in presets() {
        // Without its refiner too: `null` must not read back as the default.
        for cfg in [preset, preset.without_refiner()] {
            let json = serde_json::to_string(&cfg).unwrap();
            let decoded: DetectorConfig = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, cfg, "{name}: {json}");
        }
    }
}

/// An absent refiner is the default one; only an explicit null is none.
#[test]
fn an_absent_refiner_key_is_the_default_refiner_and_null_is_none() {
    let absent: DetectorConfig = serde_json::from_str(r#"{"merge_radius": 3.0}"#).unwrap();
    assert_eq!(absent, DetectorConfig::balanced());
    let radon: DetectorConfig =
        serde_json::from_str(r#"{"strategy": {"radon": {}}, "threshold": 0.28}"#).unwrap();
    assert_eq!(radon.refiner, saddle_point(3));
    let null: DetectorConfig = serde_json::from_str(r#"{"refiner": null}"#).unwrap();
    assert_eq!(null, DetectorConfig::balanced().without_refiner());

    let chess = serde_json::to_value(DetectorConfig::chess()).unwrap();
    assert!(chess.as_object().unwrap()["refiner"].is_null());
}

#[test]
fn image_refiner_tuning_round_trips() {
    let mut saddle = SaddlePointConfig::default();
    saddle.max_offset = 0.75;
    for base in [DetectorConfig::chess(), DetectorConfig::radon()] {
        let cfg = base.with_refiner(ImageRefiner::SaddlePoint(saddle));
        let json = serde_json::to_value(cfg).unwrap();
        assert_eq!(json["refiner"]["saddle_point"]["max_offset"], 0.75);
        let back: DetectorConfig = serde_json::from_value(json).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.without_refiner().refiner, None);
    }
}

#[test]
fn refiner_survives_a_strategy_switch() {
    let cfg = DetectorConfig::chess()
        .with_refiner(ImageRefiner::saddle_point())
        .with_radon(|r| r.ray_radius = 5);
    assert_eq!(cfg.refiner, Some(ImageRefiner::saddle_point()));
    let cfg = cfg.with_chess(|c| c.ring = ChessRing::Broad);
    assert_eq!(cfg.refiner, Some(ImageRefiner::saddle_point()));
}

#[test]
fn removed_refiner_shapes_are_rejected() {
    for json in [
        r#"{"strategy": {"chess": {"refiner": {"center_of_mass": {"radius": 2}}}}}"#,
        r#"{"strategy": {"radon": {"refiner": "peak_fit"}}}"#,
        r#"{"refiner": "center_of_mass"}"#,
        r#"{"refiner": "peak_fit"}"#,
    ] {
        assert!(
            serde_json::from_str::<DetectorConfig>(json).is_err(),
            "{json} must not parse"
        );
    }
}

#[test]
fn unknown_keys_are_rejected_and_named_at_every_level() {
    for (json, key) in [
        (r#"{"noise_sigma": 1.5}"#, "noise_sigma"),
        (
            r#"{"strategy": {"chess": {"refiner": "center_of_mass"}}}"#,
            "refiner",
        ),
        (r#"{"strategy": {"radon": {"ray_radus": 5}}}"#, "ray_radus"),
        (
            r#"{"strategy": {"chess": {"center_of_mass": {"radius": 2, "r": 1}}}}"#,
            "r",
        ),
        (r#"{"detection": {"nms": 3}}"#, "nms"),
        (
            r#"{"multiscale": {"pyramid": {"levels": 3, "min_size": 128, "refinement_radius": 3, "merge_radius": 3.0}}}"#,
            "merge_radius",
        ),
        (
            r#"{"refiner": {"saddle_point": {"max_offset": 1.0, "radius_px": 2}}}"#,
            "radius_px",
        ),
        (
            r#"{"uncertainty": {"propagated": {"noise": "estimate", "sigma": 1.0}}}"#,
            "sigma",
        ),
    ] {
        let err = serde_json::from_str::<DetectorConfig>(json)
            .expect_err(json)
            .to_string();
        assert!(
            err.contains(&format!("unknown field `{key}`")),
            "{json}: {err}"
        );
    }
}

#[test]
fn threshold_serializes_as_a_bare_number() {
    let cfg = DetectorConfig::chess().with_threshold(3.5);
    let json = serde_json::to_string(&cfg).expect("serialize config");
    assert!(json.contains("\"threshold\":3.5"));
    let decoded: DetectorConfig = serde_json::from_str(&json).expect("deserialize config");
    assert_eq!(decoded.threshold, 3.5);
}

#[test]
fn multiscale_config_round_trips_with_externally_tagged_payload() {
    let single = MultiscaleConfig::SingleScale;
    let single_json = serde_json::to_string(&single).expect("serialize single-scale");
    assert!(single_json.contains("single_scale"));
    let decoded: MultiscaleConfig =
        serde_json::from_str(&single_json).expect("deserialize single-scale");
    assert_eq!(decoded, single);

    let pyramid = MultiscaleConfig::Pyramid {
        levels: 3,
        min_size: 128,
        refinement_radius: 3,
    };
    let pyramid_json = serde_json::to_string(&pyramid).expect("serialize pyramid");
    assert!(pyramid_json.contains("pyramid"));
    let decoded: MultiscaleConfig =
        serde_json::from_str(&pyramid_json).expect("deserialize pyramid");
    assert_eq!(decoded, pyramid);
}

#[test]
fn image_refiner_round_trips_each_variant() {
    let variants = [(ImageRefiner::saddle_point(), r#"{"saddle_point":"#)];
    for (v, prefix) in variants {
        let json = serde_json::to_string(&v).expect("serialize image refiner");
        assert!(json.starts_with(prefix), "{json}");
        let decoded: ImageRefiner = serde_json::from_str(&json).expect("deserialize image refiner");
        assert_eq!(decoded, v);
    }
}

#[test]
#[allow(deprecated)]
fn uncertainty_json_shapes() {
    let shapes = [
        (Uncertainty::Off, r#""off""#),
        (
            Uncertainty::Propagated {
                noise: NoiseLevel::Estimate,
            },
            r#"{"propagated":{"noise":"estimate"}}"#,
        ),
        (
            Uncertainty::Propagated {
                noise: NoiseLevel::Known(1.25),
            },
            r#"{"propagated":{"noise":{"known":1.25}}}"#,
        ),
    ];
    for (value, json) in shapes {
        assert_eq!(serde_json::to_string(&value).unwrap(), json);
        assert_eq!(serde_json::from_str::<Uncertainty>(json).unwrap(), value);
    }
    // A bare "propagated" and a missing noise level are rejected, not
    // defaulted.
    for bad in [
        r#""propagated""#,
        r#"{"propagated":{}}"#,
        r#"{"propagated":{"noise":"known"}}"#,
    ] {
        assert!(serde_json::from_str::<Uncertainty>(bad).is_err(), "{bad}");
    }
    // The map form of the unit variant, as the Python `to_dict` writes it.
    assert_eq!(
        serde_json::from_str::<Uncertainty>(r#"{"off":null}"#).unwrap(),
        Uncertainty::Off
    );
    assert_eq!(DetectorConfig::default().uncertainty, Uncertainty::Off);
}

#[test]
#[allow(deprecated)]
fn known_noise_level_is_validated() {
    let known = |sigma| {
        DetectorConfig::chess().with_uncertainty(Uncertainty::Propagated {
            noise: NoiseLevel::Known(sigma),
        })
    };
    for bad in [-1.0f32, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            known(bad).validate(),
            Err(crate::ChessError::InvalidNoiseSigma(_))
        ));
    }
    assert!(known(0.0).validate().is_ok());
    assert!(DetectorConfig::chess().validate().is_ok());
}

#[test]
fn unit_enum_variants_serialize_as_bare_strings() {
    // Codifies the externally-tagged serde encoding for unit variants.
    // The Python from_dict paths must accept these bare strings produced
    // by serde so that Rust→JSON→Python round-trips work end-to-end.
    let json = serde_json::to_string(&MultiscaleConfig::SingleScale).unwrap();
    assert_eq!(json, "\"single_scale\"");

    let json = serde_json::to_string(&UpscaleConfig::Disabled).unwrap();
    assert_eq!(json, "\"disabled\"");
}

#[test]
fn with_chess_mutates_in_place_when_strategy_is_chess() {
    let cfg = DetectorConfig::chess().with_chess(|c| c.ring = ChessRing::Broad);
    let chess = assert_strategy_chess(&cfg);
    assert_eq!(chess.ring, ChessRing::Broad);
    // Other chess fields untouched
    assert_eq!(chess.center_of_mass, CenterOfMassConfig::default());
}

#[test]
fn with_chess_replaces_radon_preserves_threshold() {
    let cfg = DetectorConfig::radon()
        .with_threshold(5.0)
        .with_chess(|c| c.ring = ChessRing::Broad);
    // Strategy replaced with chess
    let chess = assert_strategy_chess(&cfg);
    assert_eq!(chess.ring, ChessRing::Broad);
    // Top-level threshold preserved
    assert_eq!(cfg.threshold, 5.0);
}

#[test]
fn with_radon_mutates_in_place_when_strategy_is_radon() {
    let cfg = DetectorConfig::radon().with_radon(|r| r.ray_radius = 9);
    let radon = assert_strategy_radon(&cfg);
    assert_eq!(radon.ray_radius, 9);
    // Other radon fields untouched
    assert_eq!(radon.image_upsample, 2);
}

#[test]
fn with_radon_replaces_chess_preserves_threshold() {
    let cfg = DetectorConfig::chess()
        .with_threshold(0.5)
        .with_radon(|r| r.ray_radius = 6);
    let radon = assert_strategy_radon(&cfg);
    assert_eq!(radon.ray_radius, 6);
    // Threshold preserved
    assert_eq!(cfg.threshold, 0.5);
}

#[test]
fn with_detection_sets_shared_params_for_both_strategies() {
    // ChESS strategy: shared detection params flow into ChessParams.
    let cfg = DetectorConfig::chess().with_detection(|d| {
        d.nms_radius = 7;
        d.min_cluster_size = 4;
    });
    assert_eq!(cfg.detection.nms_radius, 7);
    assert_eq!(cfg.detection.min_cluster_size, 4);
    let params = cfg.chess_params();
    assert_eq!(params.nms_radius, 7);
    assert_eq!(params.min_cluster_size, 4);

    // Radon strategy: same shared params flow into RadonDetectorParams.
    let cfg = DetectorConfig::radon().with_detection(|d| d.nms_radius = 9);
    assert_eq!(cfg.detection.nms_radius, 9);
    let params = cfg.radon_detector_params();
    assert_eq!(params.nms_radius, 9);
}

#[test]
fn chained_builder_produces_expected_state() {
    let cfg = DetectorConfig::chess()
        .with_threshold(0.15)
        .with_refiner(ImageRefiner::saddle_point());
    assert_eq!(cfg.threshold, 0.15);
    assert_eq!(
        cfg.refiner,
        Some(ImageRefiner::SaddlePoint(SaddlePointConfig::default()))
    );
}

#[test]
fn with_multiscale_sets_multiscale() {
    let cfg = DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default());
    assert_eq!(
        cfg.multiscale,
        MultiscaleConfig::Pyramid {
            levels: 3,
            min_size: 128,
            refinement_radius: 3
        }
    );
}

#[test]
fn with_upscale_sets_upscale() {
    let cfg = DetectorConfig::chess().with_upscale(UpscaleConfig::Fixed(2));
    assert_eq!(cfg.upscale, UpscaleConfig::Fixed(2));
}

#[test]
fn with_orientation_method_sets_method() {
    let method = OrientationMethod::DiskFit;
    let cfg = DetectorConfig::chess().with_orientation_method(method);
    assert_eq!(cfg.orientation_method, Some(method));
}

#[test]
fn without_orientation_clears_method() {
    let cfg = DetectorConfig::chess().without_orientation();
    assert_eq!(cfg.orientation_method, None);
    // Lowering carries the `None` through to the low-level params.
    assert_eq!(cfg.chess_params().orientation_method, None);
}

#[test]
fn default_orientation_method_is_some_ring_fit() {
    let cfg = DetectorConfig::chess();
    assert_eq!(cfg.orientation_method, Some(OrientationMethod::RingFit));
}

#[test]
fn with_merge_radius_sets_radius() {
    let cfg = DetectorConfig::chess().with_merge_radius(5.0);
    assert!((cfg.merge_radius - 5.0).abs() < f32::EPSILON);
}

#[test]
fn image_refiner_shortcut_equals_full_constructor() {
    assert_eq!(
        ImageRefiner::saddle_point(),
        ImageRefiner::SaddlePoint(SaddlePointConfig::default())
    );
}

#[test]
fn multiscale_config_pyramid_default_equals_literal() {
    assert_eq!(
        MultiscaleConfig::pyramid_default(),
        MultiscaleConfig::Pyramid {
            levels: 3,
            min_size: 128,
            refinement_radius: 3
        }
    );
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

fn error_of(cfg: DetectorConfig) -> String {
    let err = cfg.validate().expect_err("config must be rejected");
    // The detector rejects it too, and keeps its config on a failed swap.
    assert!(Detector::new(cfg).is_err());
    let mut detector = Detector::with_default();
    assert!(detector.set_config(cfg).is_err());
    assert_eq!(*detector.config(), DetectorConfig::default());
    err.to_string()
}

fn with_saddle(f: impl FnOnce(&mut SaddlePointConfig)) -> DetectorConfig {
    let mut saddle = SaddlePointConfig::default();
    f(&mut saddle);
    DetectorConfig::chess().with_refiner(ImageRefiner::SaddlePoint(saddle))
}

#[test]
fn presets_are_valid() {
    for (name, cfg) in presets() {
        assert!(cfg.validate().is_ok(), "{name}");
        assert!(cfg.without_refiner().validate().is_ok(), "{name}");
    }
}

#[test]
fn threshold_must_be_finite_and_non_negative() {
    for base in [DetectorConfig::chess(), DetectorConfig::radon()] {
        for bad in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let cfg = base.with_threshold(bad);
            assert!(matches!(
                cfg.validate(),
                Err(ChessError::InvalidThreshold(_))
            ));
            assert!(error_of(cfg).contains("threshold must be finite and >= 0"));
        }
        for good in [0.0, 0.5, 1.0] {
            base.with_threshold(good).validate().unwrap();
        }
    }
}

/// The ChESS default threshold carried over to Radon is rejected with a
/// message that names both readings of the field.
#[test]
fn radon_threshold_must_be_a_fraction() {
    let cfg = DetectorConfig::chess().with_radon(|_| {});
    assert_eq!(cfg.threshold, 30.0);
    assert!(matches!(
        cfg.validate(),
        Err(ChessError::RadonThresholdAboveOne(t)) if t == 30.0
    ));
    let message = error_of(cfg);
    for part in [
        "threshold 30",
        "fraction in [0, 1] of the frame's maximum",
        "ChESS",
        "absolute response floor",
    ] {
        assert!(message.contains(part), "{message}");
    }
    cfg.with_threshold(0.28).validate().unwrap();
    // The same value is an ordinary ChESS floor.
    cfg.with_chess(|_| {}).validate().unwrap();
}

#[test]
fn pyramid_needs_a_level() {
    let cfg =
        |levels| DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid(levels, 128, 3));
    assert!(matches!(
        cfg(0).validate(),
        Err(ChessError::ZeroPyramidLevels)
    ));
    assert!(error_of(cfg(0)).contains("levels must be >= 1"));
    cfg(1).validate().unwrap();
    // Zero is an ordinary value for the other two pyramid fields.
    DetectorConfig::chess()
        .with_multiscale(MultiscaleConfig::pyramid(3, 0, 0))
        .validate()
        .unwrap();
}

#[test]
fn merge_radius_must_be_finite_and_non_negative() {
    let base = DetectorConfig::chess();
    for bad in [-0.5, f32::NAN, f32::INFINITY] {
        let cfg = base.with_merge_radius(bad);
        assert!(matches!(
            cfg.validate(),
            Err(ChessError::InvalidMergeRadius(_))
        ));
        assert!(error_of(cfg).contains("merge_radius"));
    }
    for good in [0.0, 1e-3, 3.0] {
        base.with_merge_radius(good).validate().unwrap();
    }
}

#[test]
fn cluster_size_must_fit_the_suppression_window() {
    let cfg = |nms_radius, min_cluster_size| {
        DetectorConfig::chess().with_detection(|d| {
            d.nms_radius = nms_radius;
            d.min_cluster_size = min_cluster_size;
        })
    };
    for (nms_radius, window) in [(0, 0), (1, 8), (2, 24)] {
        cfg(nms_radius, window).validate().unwrap();
        let bad = cfg(nms_radius, window + 1);
        assert!(matches!(
            bad.validate(),
            Err(ChessError::UnreachableClusterSize { .. })
        ));
        assert!(error_of(bad).contains("min_cluster_size"));
    }
    cfg(u32::MAX, u32::MAX).validate().unwrap();
}

/// With suppression off and no cluster requirement the detector runs.
#[test]
fn zero_nms_radius_detects_without_a_cluster_size() {
    let img = chess_corners_testutil::aa_chessboard(96, 12, (0.0, 0.0), 20, 220);
    let cfg = DetectorConfig::chess().with_detection(|d| {
        d.nms_radius = 0;
        d.min_cluster_size = 0;
    });
    let corners = Detector::new(cfg).unwrap().detect_u8(&img, 96, 96).unwrap();
    assert!(!corners.is_empty());
}

#[test]
fn localizer_and_refiner_tuning_is_checked() {
    let cfg = |radius| DetectorConfig::chess().with_chess(|c| c.center_of_mass.radius = radius);
    assert!(matches!(
        cfg(-1).validate(),
        Err(ChessError::InvalidCenterOfMassRadius(-1))
    ));
    assert!(error_of(cfg(-1)).contains("center_of_mass radius"));
    cfg(0).validate().unwrap();

    for radius in [i32::MIN, -2, 0, 256, 100_000, i32::MAX] {
        let cfg = with_saddle(|s| s.radius = radius);
        assert!(matches!(
            cfg.validate(),
            Err(ChessError::InvalidSaddlePointRadius(r)) if r == radius
        ));
        assert!(error_of(cfg).contains("saddle_point radius"));
    }
    with_saddle(|s| s.radius = 1).validate().unwrap();

    // The largest radius has no room in a small image: no corner is refined.
    let img = chess_corners_testutil::aa_chessboard(96, 12, (0.0, 0.0), 20, 220);
    let mut detector = Detector::new(with_saddle(|s| s.radius = 255)).unwrap();
    assert!(detector.detect_u8(&img, 96, 96).unwrap().is_empty());

    type Field = fn(&mut SaddlePointConfig) -> &mut f32;
    let fields: [(&str, Field); 3] = [
        ("det_margin", |s| &mut s.det_margin),
        ("max_offset", |s| &mut s.max_offset),
        ("min_abs_det", |s| &mut s.min_abs_det),
    ];
    for (name, field) in fields {
        for bad in [-1.0, f32::NAN, f32::INFINITY] {
            let message = error_of(with_saddle(|s| *field(s) = bad));
            assert!(message.contains(name), "{message}");
        }
        with_saddle(|s| *field(s) = 0.0).validate().unwrap();
    }
}

/// Values documented as clamped stay valid.
#[test]
fn clamped_radon_values_are_accepted() {
    for (ray_radius, image_upsample) in [(0, 0), (0, 7), (4, 3)] {
        DetectorConfig::radon()
            .with_radon(|r| {
                r.ray_radius = ray_radius;
                r.image_upsample = image_upsample;
            })
            .validate()
            .unwrap();
    }
}
