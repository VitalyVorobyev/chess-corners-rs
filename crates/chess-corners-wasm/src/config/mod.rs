//! Typed `#[wasm_bindgen]` wrappers around `chess-corners` config
//! structs.
//!
//! ## Live nested edits
//!
//! Each wrapper stores its inner Rust value in a shared
//! `Rc<RefCell<T>>` cell, and compound wrappers (`DetectorConfig`,
//! `DetectionStrategy`, `ChessConfig`, `MultiscaleConfig`) hold `Rc`
//! handles to their children's cells. A getter returns a wrapper backed
//! by the same cell as the parent, so chained mutation propagates
//! without a round-trip:
//!
//! ```js
//! const cfg = DetectorConfig.fast();
//! cfg.strategy.chess.onRefinerReject = OnRefinerReject.KeepCenterOfMass; // works
//! cfg.multiscale = MultiscaleConfig.singleScale();                       // works
//! ```
//!
//! Setters that take a nested wrapper (e.g. `cfg.strategy = newDs`)
//! reseat the parent's `Rc` to point at the new value's cell, so
//! future getter calls return wrappers backed by the new cell. Any
//! JS reference held to the *previous* nested wrapper still
//! observes the previous cell — matching natural attribute-
//! reassignment semantics in JS.
//!
//! Single-threaded `Rc<RefCell<T>>` is sound on
//! `wasm32-unknown-unknown`; wasm-bindgen modules are not shared
//! across worker threads.
//!
//! Why a wrapper layer at all? The Rust source-of-truth structs live
//! in `chess-corners` / `chess-corners-core` and must not depend on
//! `wasm-bindgen` (per the workspace dependency rule in `AGENTS.md`).
//! These wrappers add the JS-facing attribute layer in the WASM
//! crate only.

// The bindings offer the deprecated settings until 3.0.
#![allow(deprecated)]

use std::cell::RefCell;
use std::rc::Rc;

use chess_corners::{
    ChessRing as RsChessRing, OnRefinerReject as RsOnRefinerReject,
    OrientationMethod as RsOrientationMethod,
};
use wasm_bindgen::prelude::*;

pub(crate) mod detector;
pub(crate) mod multiscale;
pub(crate) mod refiners;
pub(crate) mod strategy;
pub(crate) mod upscale;

/// Shared mutable cell used by every wrapper. Single-threaded;
/// `wasm-bindgen` instances live entirely on one JS thread.
pub(crate) type Cell<T> = Rc<RefCell<T>>;

pub(crate) fn cell<T>(value: T) -> Cell<T> {
    Rc::new(RefCell::new(value))
}

// ---------------------------------------------------------------------------
// Plain enums
// ---------------------------------------------------------------------------

/// ChESS sampling ring radius. Mirrors [`chess_corners::ChessRing`].
///
/// `Canonical` (= 0): paper-default radius-5 ring (16 samples).
/// `Broad` (= 1): radius-10 ring.
///
/// @deprecated 3.0 keeps the canonical ring only; for blurred boards lower the
/// threshold instead.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChessRing {
    Canonical = 0,
    Broad = 1,
}

impl From<ChessRing> for RsChessRing {
    fn from(v: ChessRing) -> Self {
        match v {
            ChessRing::Canonical => RsChessRing::Canonical,
            ChessRing::Broad => RsChessRing::Broad,
        }
    }
}

impl From<RsChessRing> for ChessRing {
    fn from(v: RsChessRing) -> Self {
        match v {
            RsChessRing::Canonical => ChessRing::Canonical,
            RsChessRing::Broad => ChessRing::Broad,
            _ => ChessRing::Canonical,
        }
    }
}

/// What the detector does with a corner the image refiner rejects or
/// does not converge on. Mirrors [`chess_corners::OnRefinerReject`].
///
/// `Drop` (= 0, default): drop a rejected corner, keep a non-converged one
/// at its integer-grid fit. `KeepCenterOfMass` (= 1): give either the
/// center-of-mass position. Ignored when no image refiner is set.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnRefinerReject {
    Drop = 0,
    KeepCenterOfMass = 1,
}

impl From<OnRefinerReject> for RsOnRefinerReject {
    fn from(v: OnRefinerReject) -> Self {
        match v {
            OnRefinerReject::Drop => RsOnRefinerReject::Drop,
            OnRefinerReject::KeepCenterOfMass => RsOnRefinerReject::KeepCenterOfMass,
        }
    }
}

impl From<RsOnRefinerReject> for OnRefinerReject {
    fn from(v: RsOnRefinerReject) -> Self {
        match v {
            RsOnRefinerReject::KeepCenterOfMass => OnRefinerReject::KeepCenterOfMass,
            _ => OnRefinerReject::Drop,
        }
    }
}

/// Two-axis orientation-fit method. Mirrors [`chess_corners::OrientationMethod`].
///
/// `RingFit` *(default, = 0)* — fits the parametric two-axis chessboard
/// intensity model to the 16-sample ring via Gauss-Newton. Suitable for the full range of standard
/// chessboard images.
///
/// `DiskFit` *(= 1)* — fits every pixel within 5.5 or 8 px of the corner.
/// Handles overexposed squares, print gain, unknown blur and strong
/// perspective, where `RingFit` is off by a few degrees. Several times the
/// cost of `RingFit` per corner.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrientationMethod {
    RingFit = 0,
    DiskFit = 1,
}

impl From<OrientationMethod> for RsOrientationMethod {
    fn from(v: OrientationMethod) -> Self {
        match v {
            OrientationMethod::RingFit => RsOrientationMethod::RingFit,
            OrientationMethod::DiskFit => RsOrientationMethod::DiskFit,
        }
    }
}

impl From<RsOrientationMethod> for OrientationMethod {
    fn from(v: RsOrientationMethod) -> Self {
        match v {
            RsOrientationMethod::RingFit => OrientationMethod::RingFit,
            RsOrientationMethod::DiskFit => OrientationMethod::DiskFit,
            // Any future variants map to the default.
            _ => OrientationMethod::RingFit,
        }
    }
}

// ---------------------------------------------------------------------------
// Re-exports
// ---------------------------------------------------------------------------

pub(crate) use detector::config_to_json;
pub use detector::DetectorConfig;
pub use multiscale::MultiscaleConfig;
pub use refiners::{CenterOfMassConfig, ImageRefiner, SaddlePointConfig};
pub use strategy::{ChessConfig, DetectionParams, DetectionStrategy};
pub use upscale::UpscaleConfig;

#[cfg(test)]
mod tests {
    //! Native Rust tests of the shared-cell semantics. These run on
    //! `cargo test -p chess-corners-wasm` (host target) and don't
    //! need a JS runner. wasm-bindgen-test would be needed to
    //! exercise the JS-facing getter/setter mangling, but the cell
    //! plumbing is what matters for the live-edit guarantee and is
    //! identical on host and on wasm32.

    use super::*;
    use chess_corners::{
        ChessRing as RsChessRingCheck, DetectionStrategy as RsDetectionStrategy,
        DetectorConfig as RsDetectorConfig, MultiscaleConfig as RsMultiscaleConfig,
        OrientationMethod as RsOrientationMethod, UpscaleConfig as RsUpscaleConfig,
    };

    #[test]
    fn leaf_edits_propagate_through_center_of_mass_chain() {
        // Models the JS chain `cfg.strategy.chess.centerOfMass.radius = 3`:
        // every intermediate wrapper shares the underlying cell.
        let cfg = DetectorConfig::new();
        cfg.strategy().chess().center_of_mass().set_radius(3);

        let RsDetectionStrategy::Chess(c) = cfg.snapshot().strategy else {
            panic!("expected chess strategy")
        };
        assert_eq!(c.center_of_mass.radius, 3);
    }

    #[test]
    fn assigning_center_of_mass_copies_into_existing_cell() {
        let cfg = DetectorConfig::new();
        let observer = cfg.strategy().chess().center_of_mass();
        let mut com = CenterOfMassConfig::new();
        com.set_radius(4);
        cfg.strategy().chess().set_center_of_mass(&com);
        assert_eq!(observer.radius(), 4);
    }

    #[test]
    fn on_refiner_reject_reaches_the_rust_config() {
        let cfg = DetectorConfig::chess();
        let RsDetectionStrategy::Chess(c) = cfg.snapshot().strategy else {
            panic!("expected chess strategy")
        };
        assert_eq!(c.on_refiner_reject, chess_corners::OnRefinerReject::Drop);
        cfg.strategy()
            .chess()
            .set_on_refiner_reject(OnRefinerReject::KeepCenterOfMass);
        let RsDetectionStrategy::Chess(c) = cfg.snapshot().strategy else {
            panic!("expected chess strategy")
        };
        assert_eq!(
            c.on_refiner_reject,
            chess_corners::OnRefinerReject::KeepCenterOfMass
        );
    }

    #[test]
    fn chess_config_field_edits_propagate() {
        let cfg = DetectorConfig::chess();
        let mut chess = cfg.strategy().chess();
        chess.set_ring(ChessRing::Broad);

        let snap = cfg.snapshot();
        let RsDetectionStrategy::Chess(s) = snap.strategy else {
            panic!("expected chess strategy")
        };
        assert_eq!(s.ring, RsChessRingCheck::Broad);
    }

    #[test]
    fn detection_field_edits_propagate() {
        let cfg = DetectorConfig::chess();
        let mut detection = cfg.detection();
        detection.set_nms_radius(7);
        detection.set_min_cluster_size(3);

        let snap = cfg.snapshot();
        assert_eq!(snap.detection.nms_radius, 7);
        assert_eq!(snap.detection.min_cluster_size, 3);
    }

    #[test]
    fn multiscale_pyramid_factory_round_trips_to_snapshot() {
        // The `levels`/`minSize`/`refinementRadius` getters return
        // `Result<_, JsValue>` and panic on host targets because
        // `JsValue` is wasm32-only. So we round-trip through the
        // snapshot, which exercises the same internal storage cells
        // without crossing the wasm-bindgen boundary.
        let mut cfg = DetectorConfig::chess();
        cfg.set_multiscale(&MultiscaleConfig::pyramid(4, 64, 5));
        assert_eq!(cfg.multiscale().kind(), "pyramid");

        let snap = cfg.snapshot();
        let RsMultiscaleConfig::Pyramid {
            levels,
            min_size,
            refinement_radius,
        } = snap.multiscale
        else {
            panic!("expected pyramid")
        };
        assert_eq!(levels, 4);
        assert_eq!(min_size, 64);
        assert_eq!(refinement_radius, 5);
    }

    #[test]
    fn multiscale_assigning_wrapper_swaps_to_single_scale() {
        let mut cfg = DetectorConfig::fast();
        assert_eq!(cfg.multiscale().kind(), "pyramid");
        cfg.set_multiscale(&MultiscaleConfig::single_scale());
        assert_eq!(cfg.multiscale().kind(), "single_scale");

        let snap = cfg.snapshot();
        assert!(matches!(snap.multiscale, RsMultiscaleConfig::SingleScale));
    }

    #[test]
    fn threshold_numeric_round_trip() {
        let mut cfg = DetectorConfig::new();
        cfg.set_threshold(3.5);
        assert!((cfg.threshold() - 3.5).abs() < f32::EPSILON);
        let snap = cfg.snapshot();
        assert!((snap.threshold - 3.5).abs() < f32::EPSILON);
    }

    #[test]
    fn cfg_threshold_propagates() {
        let mut cfg = DetectorConfig::new();
        cfg.set_threshold(0.15);
        let snap = cfg.snapshot();
        assert!((snap.threshold - 0.15).abs() < f32::EPSILON);

        cfg.set_threshold(0.25);
        let snap2 = cfg.snapshot();
        assert!((snap2.threshold - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn upscale_fixed_factor_round_trips() {
        // The `factor` getter/setter returns `Result<_, JsValue>` and
        // panics on host targets; round-trip through the snapshot.
        let mut cfg = DetectorConfig::new();
        cfg.set_upscale(&UpscaleConfig::fixed(3));
        assert_eq!(cfg.upscale().kind(), "fixed");
        let snap = cfg.snapshot();
        assert!(matches!(snap.upscale, RsUpscaleConfig::Fixed(3)));
    }

    #[test]
    fn upscale_disabled_round_trips() {
        let cfg = DetectorConfig::new();
        assert_eq!(cfg.upscale().kind(), "disabled");
        let snap = cfg.snapshot();
        assert!(matches!(snap.upscale, RsUpscaleConfig::Disabled));
    }

    #[test]
    fn upscale_assigning_wrapper_swaps_to_fixed() {
        let mut cfg = DetectorConfig::new();
        cfg.set_upscale(&UpscaleConfig::fixed(4));
        assert_eq!(cfg.upscale().kind(), "fixed");
        let snap = cfg.snapshot();
        assert!(matches!(snap.upscale, RsUpscaleConfig::Fixed(4)));
    }

    #[test]
    fn snapshot_returns_independent_state() {
        let cfg = DetectorConfig::new();
        let mut cfg_mut = cfg;
        cfg_mut.set_threshold(0.1);
        let snap = cfg_mut.snapshot();
        // Replace the threshold after snapshotting — snapshot must not move.
        cfg_mut.set_threshold(0.9);
        assert!((snap.threshold - 0.1).abs() < 1e-6);
    }

    #[test]
    fn orientation_method_round_trips_all_variants() {
        let cases = [
            (OrientationMethod::RingFit, RsOrientationMethod::RingFit),
            (OrientationMethod::DiskFit, RsOrientationMethod::DiskFit),
        ];

        for (wasm_variant, rs_variant) in cases {
            let mut cfg = DetectorConfig::new();
            cfg.set_orientation_method(Some(wasm_variant));
            assert_eq!(cfg.orientation_method(), Some(wasm_variant));
            let snap = cfg.snapshot();
            assert_eq!(
                snap.orientation_method,
                Some(rs_variant),
                "snapshot mismatch for {wasm_variant:?}"
            );
        }
    }

    #[test]
    fn without_orientation_clears_method() {
        let cfg = DetectorConfig::chess().without_orientation();
        assert_eq!(cfg.orientation_method(), None);
        assert_eq!(cfg.snapshot().orientation_method, None);
    }

    /// Every factory, the constructor included, is the Rust config of its name.
    #[test]
    fn factories_are_the_rust_presets() {
        for (name, js, rust) in [
            ("new", DetectorConfig::new(), RsDetectorConfig::default()),
            ("fast", DetectorConfig::fast(), RsDetectorConfig::fast()),
            (
                "balanced",
                DetectorConfig::balanced(),
                RsDetectorConfig::balanced(),
            ),
            (
                "thorough",
                DetectorConfig::thorough(),
                RsDetectorConfig::thorough(),
            ),
            ("chess", DetectorConfig::chess(), RsDetectorConfig::chess()),
        ] {
            assert_eq!(js.snapshot(), rust, "{name}");
        }
    }

    #[test]
    fn chess_preset_is_single_scale() {
        let cfg = DetectorConfig::chess();
        let snap = cfg.snapshot();
        assert!(
            matches!(snap.strategy, RsDetectionStrategy::Chess(_)),
            "chess() preset must use Chess strategy"
        );
        assert!(
            matches!(snap.multiscale, RsMultiscaleConfig::SingleScale),
            "chess() preset must be single-scale"
        );
    }

    #[test]
    fn pyramid_default_has_three_levels() {
        let ms = MultiscaleConfig::pyramid_default();
        assert_eq!(ms.kind(), "pyramid");
        // levels / min_size / refinement_radius must equal the facade defaults (3/128/3).
        let snap = ms.snapshot();
        assert!(
            matches!(
                snap,
                RsMultiscaleConfig::Pyramid {
                    levels: 3,
                    min_size: 128,
                    refinement_radius: 3,
                }
            ),
            "pyramid_default must equal (3, 128, 3); got {snap:?}"
        );
    }

    #[test]
    fn with_threshold_builder_returns_new_config() {
        let cfg = DetectorConfig::chess();
        let snap_before = cfg.snapshot();
        let before_val = snap_before.threshold;

        let cfg2 = cfg.with_threshold(0.12);
        let snap2 = cfg2.snapshot();
        assert!((snap2.threshold - 0.12).abs() < f32::EPSILON);

        // Original is unchanged.
        let snap_orig = cfg.snapshot();
        assert!((snap_orig.threshold - before_val).abs() < f32::EPSILON);
    }

    #[test]
    fn with_multiscale_builder_returns_new_config() {
        let cfg = DetectorConfig::chess();
        let ms = MultiscaleConfig::pyramid(4, 64, 5);
        let cfg2 = cfg.with_multiscale(&ms);
        let snap = cfg2.snapshot();
        assert!(
            matches!(
                snap.multiscale,
                RsMultiscaleConfig::Pyramid {
                    levels: 4,
                    min_size: 64,
                    refinement_radius: 5,
                }
            ),
            "with_multiscale must propagate to snapshot; got {snap:?}"
        );

        // Original is unchanged.
        let snap_orig = cfg.snapshot();
        assert!(matches!(
            snap_orig.multiscale,
            RsMultiscaleConfig::SingleScale
        ));
    }

    #[test]
    fn with_upscale_builder_returns_new_config() {
        let cfg = DetectorConfig::chess();
        let up = UpscaleConfig::fixed(2);
        let cfg2 = cfg.with_upscale(&up);
        let snap = cfg2.snapshot();
        assert!(matches!(snap.upscale, RsUpscaleConfig::Fixed(2)));
        // Original is unchanged.
        let snap_orig = cfg.snapshot();
        assert!(matches!(snap_orig.upscale, RsUpscaleConfig::Disabled));
    }

    #[test]
    fn with_orientation_method_builder_returns_new_config() {
        let cfg = DetectorConfig::chess();
        let cfg2 = cfg.with_orientation_method(OrientationMethod::DiskFit);
        let snap = cfg2.snapshot();
        assert_eq!(snap.orientation_method, Some(RsOrientationMethod::DiskFit));
        // Original is unchanged.
        let snap_orig = cfg.snapshot();
        assert_eq!(
            snap_orig.orientation_method,
            Some(RsOrientationMethod::RingFit)
        );
    }

    #[test]
    fn with_merge_radius_builder_returns_new_config() {
        let cfg = DetectorConfig::chess();
        let cfg2 = cfg.with_merge_radius(7.5);
        let snap = cfg2.snapshot();
        assert!((snap.merge_radius - 7.5).abs() < f32::EPSILON);
        // Original is unchanged.
        let snap_orig = cfg.snapshot();
        assert!((snap_orig.merge_radius - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn image_refiner_round_trips_through_wrapper_and_json() {
        let mut saddle = SaddlePointConfig::new();
        saddle.set_max_offset(4.0);
        let refiner = ImageRefiner::saddle_point_with(&saddle);
        assert_eq!(refiner.kind(), "saddle_point");
        assert_eq!(refiner.get_saddle_point().max_offset(), 4.0);
        // The payload is a copy: later edits do not leak in.
        saddle.set_max_offset(1.0);
        assert_eq!(refiner.get_saddle_point().max_offset(), 4.0);

        let cfg = DetectorConfig::chess();
        assert_eq!(cfg.snapshot().refiner, None);
        let on = cfg.with_refiner(&refiner);
        assert_eq!(on.snapshot().refiner, Some(refiner.snapshot()));
        assert_eq!(cfg.snapshot().refiner, None, "original unchanged");
        assert!(on.refiner().ok().flatten().is_some());

        let json = serde_json::to_value(on.snapshot()).unwrap();
        assert_eq!(json["refiner"]["saddle_point"]["max_offset"], 4.0);
        let back: RsDetectorConfig = serde_json::from_value(json).unwrap();
        assert_eq!(back, on.snapshot());

        let off = on.without_refiner();
        assert_eq!(off.snapshot().refiner, None);
        assert!(off.refiner().ok().flatten().is_none());
        assert_eq!(
            serde_json::to_value(off.snapshot()).unwrap()["refiner"],
            serde_json::Value::Null
        );

        let default_payload = ImageRefiner::saddle_point();
        assert_eq!(
            default_payload.snapshot(),
            chess_corners::ImageRefiner::saddle_point()
        );
    }

    #[test]
    fn removed_refiner_json_shapes_are_rejected() {
        let text = r#"{"strategy": {"chess": {"refiner": "center_of_mass"}}}"#;
        assert!(serde_json::from_str::<RsDetectorConfig>(text).is_err());
        let ok: RsDetectorConfig =
            serde_json::from_str(r#"{"refiner": {"saddle_point": {}}}"#).unwrap();
        assert_eq!(
            ok.refiner,
            Some(chess_corners::ImageRefiner::saddle_point())
        );
    }

    // The following tests use js_sys::Object / js_sys::Reflect which panic on
    // non-wasm32 targets ("cannot call wasm-bindgen imported functions on
    // non-wasm targets"). They are gated to wasm32 so `cargo test` on the
    // host continues to work. They run under `wasm-pack test` / wasm-bindgen-test.
    #[cfg(target_arch = "wasm32")]
    #[test]
    fn with_chess_opts_ring() {
        let cfg = DetectorConfig::chess();
        let opts = js_sys::Object::new();
        js_sys::Reflect::set(
            &opts,
            &JsValue::from_str("ring"),
            &JsValue::from_f64(ChessRing::Broad as u8 as f64),
        )
        .unwrap();
        let cfg2 = cfg.with_chess(&opts).expect("with_chess must succeed");
        let snap = cfg2.snapshot();
        let RsDetectionStrategy::Chess(c) = snap.strategy else {
            panic!("expected chess strategy")
        };
        assert_eq!(c.ring, chess_corners::ChessRing::Broad);
    }

    #[cfg(target_arch = "wasm32")]
    #[test]
    fn with_detection_opts_set_the_params() {
        let cfg = DetectorConfig::chess();
        let opts = js_sys::Object::new();
        js_sys::Reflect::set(
            &opts,
            &JsValue::from_str("nmsRadius"),
            &JsValue::from_f64(7.0),
        )
        .unwrap();
        js_sys::Reflect::set(
            &opts,
            &JsValue::from_str("minClusterSize"),
            &JsValue::from_f64(3.0),
        )
        .unwrap();
        let cfg2 = cfg
            .with_detection(&opts)
            .expect("with_detection must succeed");
        let snap = cfg2.snapshot();
        assert_eq!(snap.detection.nms_radius, 7);
        assert_eq!(snap.detection.min_cluster_size, 3);
    }

    #[cfg(target_arch = "wasm32")]
    #[test]
    fn with_chess_opts_unknown_key_returns_error() {
        let cfg = DetectorConfig::chess();
        let opts = js_sys::Object::new();
        js_sys::Reflect::set(
            &opts,
            &JsValue::from_str("unknownField"),
            &JsValue::from_f64(1.0),
        )
        .unwrap();
        let err = cfg
            .with_chess(&opts)
            .expect_err("unknown key must produce an error");
        let msg = err.as_string().unwrap_or_default();
        assert!(
            msg.contains("unexpected option: 'unknownField'"),
            "error message must name the unknown key; got: {msg}"
        );
    }

    /// Pin the integer discriminants of every `#[wasm_bindgen]` numeric enum.
    ///
    /// wasm-bindgen exposes these values to JavaScript callers as plain
    /// numbers, so reordering or renumbering a variant is a breaking change
    /// for existing JS/TS consumers.  This test catches any accidental
    /// reordering at `cargo test` time, before the WASM package is published.
    #[test]
    fn enum_discriminants_are_pinned() {
        // ChessRing
        assert_eq!(ChessRing::Canonical as u32, 0);
        assert_eq!(ChessRing::Broad as u32, 1);

        // OrientationMethod
        assert_eq!(OrientationMethod::RingFit as u32, 0);
        assert_eq!(OrientationMethod::DiskFit as u32, 1);
    }
}
