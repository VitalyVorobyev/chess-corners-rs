use chess_corners_core::OrientationMethod;
use serde::{Deserialize, Serialize};

use crate::{ChessError, Detector};

use super::{DetectorConfig, ImageRefiner, OnReject, SaddlePoint, SearchScale};

/// Every preset, under the name of its constructor.
fn presets() -> [(&'static str, DetectorConfig); 3] {
    [
        ("fast", DetectorConfig::fast()),
        ("balanced", DetectorConfig::balanced()),
        ("thorough", DetectorConfig::thorough()),
    ]
}

fn saddle_point(radius: i32, on_reject: OnReject) -> Option<ImageRefiner> {
    Some(ImageRefiner::SaddlePoint(SaddlePoint { radius, on_reject }))
}

fn parse(json: &str) -> Result<DetectorConfig, serde_json::Error> {
    serde_json::from_str(json)
}

#[test]
fn the_presets_have_these_values() {
    let balanced = DetectorConfig {
        threshold: 60.0,
        scale: SearchScale::Full,
        refiner: saddle_point(3, OnReject::Drop),
        orientation: Some(OrientationMethod::RingFit),
    };
    assert_eq!(DetectorConfig::balanced(), balanced);
    let scale = SearchScale::Half;
    assert_eq!(DetectorConfig::fast(), DetectorConfig { scale, ..balanced });
    assert_eq!(
        DetectorConfig::thorough(),
        DetectorConfig {
            threshold: 30.0,
            scale: SearchScale::Double,
            refiner: saddle_point(2, OnReject::KeepCenterOfMass),
            ..balanced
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
fn each_builder_sets_its_field() {
    let cfg = DetectorConfig::balanced()
        .with_threshold(15.0)
        .with_scale(SearchScale::Triple)
        .with_refiner(SaddlePoint::new(1).with_on_reject(OnReject::KeepCenterOfMass))
        .with_orientation(OrientationMethod::DiskFit);
    let expected = DetectorConfig {
        threshold: 15.0,
        scale: SearchScale::Triple,
        refiner: saddle_point(1, OnReject::KeepCenterOfMass),
        orientation: Some(OrientationMethod::DiskFit),
    };
    assert_eq!(cfg, expected);
    let without = cfg.without_refiner().without_orientation();
    assert_eq!((without.refiner, without.orientation), (None, None));
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

/// The names in a file are a contract with every binding.
#[test]
fn a_config_is_written_like_this() {
    assert_eq!(
        serde_json::to_string(&DetectorConfig::thorough()).unwrap(),
        r#"{"threshold":30.0,"scale":"double","refiner":{"saddle_point":{"radius":2,"on_reject":"keep_center_of_mass"}},"orientation":"ring_fit"}"#
    );
    for (scale, name) in [
        (SearchScale::Half, "half"),
        (SearchScale::Full, "full"),
        (SearchScale::Double, "double"),
        (SearchScale::Triple, "triple"),
        (SearchScale::Quadruple, "quadruple"),
    ] {
        assert_eq!(serde_json::to_value(scale).unwrap(), name);
        let cfg = parse(&format!(r#"{{"scale": "{name}"}}"#)).unwrap();
        assert_eq!(cfg, DetectorConfig::balanced().with_scale(scale));
    }
}

#[test]
fn configs_round_trip() {
    for (name, preset) in presets() {
        // `null` must not read back as the default.
        let bare = preset.without_refiner().without_orientation();
        for cfg in [preset, bare] {
            let json = serde_json::to_string(&cfg).unwrap();
            assert_eq!(parse(&json).unwrap(), cfg, "{name}: {json}");
        }
    }
}

#[test]
fn an_absent_key_is_the_default_and_null_is_none() {
    assert_eq!(parse("{}").unwrap(), DetectorConfig::balanced());
    assert_eq!(
        parse(r#"{"refiner": null, "orientation": null}"#).unwrap(),
        DetectorConfig::balanced()
            .without_refiner()
            .without_orientation()
    );
    assert_eq!(
        parse(r#"{"refiner": {"saddle_point": {"radius": 1}}}"#).unwrap(),
        DetectorConfig::balanced().with_refiner(SaddlePoint::new(1))
    );
}

#[test]
fn a_refiner_needs_a_radius() {
    let err = parse(r#"{"refiner": {"saddle_point": {}}}"#).unwrap_err();
    assert!(err.to_string().contains("missing field `radius`"), "{err}");
}

#[test]
fn unknown_keys_and_values_are_named() {
    for (json, message) in [
        (r#"{"noise_sigma": 1.5}"#, "unknown field `noise_sigma`"),
        (
            r#"{"refiner": {"saddle_point": {"radius": 2, "iterations": 9}}}"#,
            "unknown field `iterations`",
        ),
        (r#"{"scale": "quintuple"}"#, "unknown variant `quintuple`"),
        (r#"{"refiner": "peak_fit"}"#, "unknown variant `peak_fit`"),
    ] {
        let err = parse(json).expect_err(json).to_string();
        assert!(err.starts_with(message), "{json}: {err}");
    }
}

/// A file of version 2.x has many keys that are gone. One error explains it.
#[test]
fn a_file_of_an_older_version_says_what_to_do() {
    for (json, key, instead) in [
        (
            r#"{"strategy": {"chess": {"ring": "canonical"}}, "merge_radius": 3.0}"#,
            "strategy",
            "`on_reject`",
        ),
        (
            r#"{"threshold": 0.28, "strategy": {"radon": {"ray_radius": 4}}}"#,
            "strategy",
            "`thorough`",
        ),
        (
            r#"{"detection": {"nms_radius": 2}}"#,
            "detection",
            "constants",
        ),
        (
            r#"{"multiscale": "single_scale"}"#,
            "multiscale",
            r#""scale": "half""#,
        ),
        (r#"{"upscale": {"fixed": 2}}"#, "upscale", "`\"scale\": "),
        (
            r#"{"orientation_method": null}"#,
            "orientation_method",
            "`orientation`",
        ),
        (r#"{"merge_radius": 3.0}"#, "merge_radius", "3 px"),
        (r#"{"uncertainty": "off"}"#, "uncertainty", "0.05 px"),
        (
            r#"{"refiner": {"saddle_point": {"radius": 2, "max_offset": 1.5}}}"#,
            "max_offset",
            "1.5 px",
        ),
    ] {
        let message = parse(json).expect_err(json).to_string();
        assert!(
            message.starts_with("this is a configuration of chess-corners 2.x"),
            "{json}: {message}"
        );
        let advice = message.split_once(&format!("`{key}`: ")).expect(json).1;
        assert!(advice.contains(instead), "{json}: {message}");
        assert!(message.contains("part-13-migrating-to-3.0.html"));
    }
}

/// An inherent function of the same name would be preferred to the trait's.
#[test]
fn a_call_by_name_reaches_the_traits() {
    let mut old = serde_json::Deserializer::from_str(r#"{"merge_radius": 3.0}"#);
    let message = DetectorConfig::deserialize(&mut old)
        .unwrap_err()
        .to_string();
    assert!(message.contains("chess-corners 2.x"), "{message}");

    let cfg = DetectorConfig::thorough();
    let value = DetectorConfig::serialize(&cfg, serde_json::value::Serializer).unwrap();
    assert_eq!(DetectorConfig::deserialize(value).unwrap(), cfg);
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// What the detector says about a config it must reject.
fn error_of(cfg: DetectorConfig) -> ChessError {
    assert!(Detector::new(cfg).is_err());
    let mut detector = Detector::with_default();
    assert!(detector.set_config(cfg).is_err());
    // A failed swap keeps the config.
    assert_eq!(*detector.config(), DetectorConfig::default());
    cfg.validate().expect_err("config must be rejected")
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
    let base = DetectorConfig::balanced();
    for bad in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = error_of(base.with_threshold(bad));
        assert!(matches!(err, ChessError::InvalidThreshold(_)));
        assert!(err.to_string().contains("threshold must be finite"));
    }
    for good in [0.0, 0.5, 300.0] {
        base.with_threshold(good).validate().unwrap();
    }
}

#[test]
fn saddle_point_radius_must_be_in_range() {
    let with_radius = |r| DetectorConfig::balanced().with_refiner(SaddlePoint::new(r));
    for bad in [i32::MIN, 0, 256, i32::MAX] {
        let err = error_of(with_radius(bad));
        assert!(matches!(err, ChessError::InvalidSaddlePointRadius(r) if r == bad));
        assert!(err.to_string().contains("saddle_point radius"));
    }
    with_radius(1).validate().unwrap();

    // The largest radius has no room in a small image: no corner is refined.
    let img = chess_corners_testutil::aa_chessboard(96, 12, (0.0, 0.0), 20, 220);
    let mut detector = Detector::new(with_radius(255)).unwrap();
    assert!(detector.detect_u8(&img, 96, 96).unwrap().is_empty());
}
