//! Conversions between the flat C ABI types and the `chess-corners` facade
//! types.
//!
//! # Ownership
//!
//! Corner arrays returned through [`crate::cc_result`] are allocated by
//! [`crate::cc_detect_u8`] as a `Box<[cc_corner]>` and released by
//! [`crate::cc_result_free`], which reconstructs and drops that exact box.
//! The library both allocates and frees the array, so it never crosses an
//! allocator boundary.
//!
//! # Reentrancy
//!
//! Every function here is a pure transformation of its arguments and holds
//! no global state, so the C ABI built on top of them is fully reentrant.
//!
//! # Panic-safety
//!
//! Conversions never panic on adversarial C input: out-of-range enum tags
//! map to [`crate::cc_status::CC_ERR_INVALID_CONFIG`] instead of panicking.
//! Detection itself is wrapped in `catch_unwind` by the callers.

// The C ABI offers the deprecated settings until 3.0.
#![allow(deprecated)]

use chess_corners::{
    ChessError, ChessRing, CornerDescriptor, DetectionStrategy, DetectorConfig, ImageRefiner,
    MultiscaleConfig, OnRefinerReject, OrientationMethod, SaddlePointConfig, UpscaleConfig,
};

use crate::{
    cc_axis, cc_chess_ring_t, cc_config, cc_corner, cc_image_refiner_t, cc_on_refiner_reject_t,
    cc_status, CC_CHESS_RING_BROAD, CC_CHESS_RING_CANONICAL, CC_IMAGE_REFINER_NONE,
    CC_IMAGE_REFINER_SADDLE_POINT, CC_ON_REFINER_REJECT_DROP,
    CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS, CC_ORIENTATION_DISK_FIT, CC_ORIENTATION_NONE,
    CC_ORIENTATION_RING_FIT, CC_STRATEGY_CHESS,
};

/// Convert a flat [`cc_config`] into a facade [`DetectorConfig`].
///
/// The flat config carries every `DetectorConfig` knob except the ones
/// [`cc_config`] documents as fixed. Fields that do not apply are ignored:
/// `pyramid_levels` without `multiscale`, and `refiner_radius`
/// without a refiner.
///
/// Returns [`cc_status::CC_ERR_INVALID_CONFIG`] on an unknown enum tag or
/// a `pyramid_levels` out of range, and [`cc_status::CC_ERR_UPSCALE`] on an invalid `upscale_factor`.
/// The other values are checked by `Detector::new` (see [`map_error`]).
pub(crate) fn to_detector_config(cfg: &cc_config) -> Result<DetectorConfig, cc_status> {
    let orientation_method: Option<OrientationMethod> = match cfg.orientation_method {
        CC_ORIENTATION_RING_FIT => Some(OrientationMethod::RingFit),
        CC_ORIENTATION_DISK_FIT => Some(OrientationMethod::DiskFit),
        CC_ORIENTATION_NONE => None,
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };

    let refiner = match cfg.refiner {
        CC_IMAGE_REFINER_NONE => None,
        CC_IMAGE_REFINER_SADDLE_POINT => {
            let mut saddle_point = SaddlePointConfig::default();
            if cfg.refiner_radius != 0 {
                saddle_point.radius = i32::try_from(cfg.refiner_radius)
                    .map_err(|_| cc_status::CC_ERR_INVALID_CONFIG)?;
            }
            Some(ImageRefiner::SaddlePoint(saddle_point))
        }
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };

    // `0` is the explicit off-state; any other value is a fixed factor
    // validated by the facade's single source of truth for upscale
    // validity (invalid factors, including `1`, map to `CC_ERR_UPSCALE`).
    let upscale = match cfg.upscale_factor {
        0 => UpscaleConfig::disabled(),
        k => UpscaleConfig::fixed(k),
    };
    upscale.validate().map_err(|_| cc_status::CC_ERR_UPSCALE)?;

    if cfg.strategy != CC_STRATEGY_CHESS {
        return Err(cc_status::CC_ERR_INVALID_CONFIG);
    }
    let ring = match cfg.chess_ring {
        CC_CHESS_RING_CANONICAL => ChessRing::Canonical,
        CC_CHESS_RING_BROAD => ChessRing::Broad,
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };
    let on_refiner_reject = match cfg.on_refiner_reject {
        CC_ON_REFINER_REJECT_DROP => OnRefinerReject::Drop,
        CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS => OnRefinerReject::KeepCenterOfMass,
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };

    let multiscale = match (cfg.multiscale != 0, cfg.pyramid_levels) {
        (false, _) => MultiscaleConfig::SingleScale,
        (true, 0) => MultiscaleConfig::pyramid_default(),
        (true, 1) => return Err(cc_status::CC_ERR_INVALID_CONFIG),
        (true, levels) => {
            let levels = u8::try_from(levels).map_err(|_| cc_status::CC_ERR_INVALID_CONFIG)?;
            pyramid(levels)
        }
    };
    let mut base = DetectorConfig::chess()
        .with_chess(|c| {
            c.ring = ring;
            c.on_refiner_reject = on_refiner_reject;
        })
        .with_threshold(cfg.threshold)
        .with_multiscale(multiscale)
        .with_upscale(upscale)
        .with_merge_radius(cfg.merge_radius)
        .with_detection(|d| {
            d.nms_radius = cfg.nms_radius;
            d.min_cluster_size = cfg.min_cluster_size;
        });
    base.refiner = refiner;
    Ok(match orientation_method {
        Some(method) => base.with_orientation_method(method),
        None => base.without_orientation(),
    })
}

/// The default pyramid with another number of levels.
fn pyramid(levels: u8) -> MultiscaleConfig {
    let mut pyramid = MultiscaleConfig::pyramid_default();
    if let MultiscaleConfig::Pyramid { levels: l, .. } = &mut pyramid {
        *l = levels;
    }
    pyramid
}

/// Flatten a facade [`DetectorConfig`] into a [`cc_config`].
///
/// Every exposed knob is carried faithfully, so a preset round-trips back
/// through [`to_detector_config`] to the original config. `pyramid_levels` and
/// `refiner_radius` stay `0` where that already selects the config's value.
pub(crate) fn flatten(config: &DetectorConfig) -> cc_config {
    let chess = match config.strategy {
        DetectionStrategy::Chess(chess) => chess,
        // A variant without a C encoding is a bug, never mapped to another
        // one (the presets trap the panic).
        other => panic!("strategy {other:?} has no C encoding"),
    };
    let (refiner, refiner_radius): (cc_image_refiner_t, u32) = match config.refiner {
        None => (CC_IMAGE_REFINER_NONE, 0),
        Some(ImageRefiner::SaddlePoint(c)) if c.radius == SaddlePointConfig::default().radius => {
            (CC_IMAGE_REFINER_SADDLE_POINT, 0)
        }
        Some(ImageRefiner::SaddlePoint(c)) => {
            (CC_IMAGE_REFINER_SADDLE_POINT, c.radius.unsigned_abs())
        }
        // `ImageRefiner` is `#[non_exhaustive]`: a variant added to the
        // facade without a C encoding is a bug, never mapped to another one
        // (the presets trap the panic).
        Some(other) => panic!("image refiner {other:?} has no C encoding"),
    };
    let (multiscale, pyramid_levels) = match config.multiscale {
        MultiscaleConfig::SingleScale => (0, 0),
        pyramid if pyramid == MultiscaleConfig::pyramid_default() => (1, 0),
        MultiscaleConfig::Pyramid { levels, .. } => (1, u32::from(levels)),
        // A variant without a C encoding is a bug, never mapped to another
        // one (the presets trap the panic).
        other => panic!("multiscale {other:?} has no C encoding"),
    };
    let orientation_method = match config.orientation_method {
        None => CC_ORIENTATION_NONE,
        Some(OrientationMethod::RingFit) => CC_ORIENTATION_RING_FIT,
        Some(OrientationMethod::DiskFit) => CC_ORIENTATION_DISK_FIT,
        Some(_) => CC_ORIENTATION_RING_FIT,
    };
    let upscale_factor = match config.upscale {
        UpscaleConfig::Disabled => 0,
        UpscaleConfig::Fixed(k) => k,
        // Future variants have no flat factor; report the off-state.
        _ => 0,
    };
    cc_config {
        strategy: CC_STRATEGY_CHESS,
        threshold: config.threshold,
        nms_radius: config.detection.nms_radius,
        min_cluster_size: config.detection.min_cluster_size,
        refiner,
        orientation_method,
        multiscale,
        merge_radius: config.merge_radius,
        upscale_factor,
        chess_ring: chess_ring_tag(chess.ring),
        on_refiner_reject: on_refiner_reject_tag(chess.on_refiner_reject),
        pyramid_levels,
        refiner_radius,
    }
}

fn on_refiner_reject_tag(policy: OnRefinerReject) -> cc_on_refiner_reject_t {
    match policy {
        OnRefinerReject::Drop => CC_ON_REFINER_REJECT_DROP,
        OnRefinerReject::KeepCenterOfMass => CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS,
        // A variant without a C encoding is a bug, never mapped to another
        // one (the presets trap the panic).
        other => panic!("on_refiner_reject {other:?} has no C encoding"),
    }
}

fn chess_ring_tag(ring: ChessRing) -> cc_chess_ring_t {
    match ring {
        ChessRing::Canonical => CC_CHESS_RING_CANONICAL,
        ChessRing::Broad => CC_CHESS_RING_BROAD,
        // Future variants have no flat tag; fall back to the canonical ring.
        _ => CC_CHESS_RING_CANONICAL,
    }
}

/// Convert a facade [`CornerDescriptor`] into a [`cc_corner`].
///
/// When the descriptor's orientation fit was skipped (`axes` is `None`),
/// `has_orientation` is `0` and `axes` is zeroed; otherwise `has_orientation`
/// is `1` and `axes` carries the fitted directions.
pub(crate) fn corner_to_ffi(corner: &CornerDescriptor) -> cc_corner {
    let zero_axis = cc_axis {
        angle: 0.0,
        fit_std_error: 0.0,
    };
    let (axes, has_orientation) = match corner.axes {
        Some(axes) => (
            [
                cc_axis {
                    angle: axes[0].angle,
                    fit_std_error: axes[0].fit_std_error,
                },
                cc_axis {
                    angle: axes[1].angle,
                    fit_std_error: axes[1].fit_std_error,
                },
            ],
            1,
        ),
        None => ([zero_axis; 2], 0),
    };
    cc_corner {
        x: corner.x,
        y: corner.y,
        response: corner.response,
        axes,
        has_orientation,
    }
}

/// Map a facade [`ChessError`] onto a [`cc_status`].
pub(crate) fn map_error(err: &ChessError) -> cc_status {
    match err {
        ChessError::DimensionMismatch { .. } => cc_status::CC_ERR_DIMENSION_MISMATCH,
        ChessError::Upscale(_) => cc_status::CC_ERR_UPSCALE,
        _ => cc_status::CC_ERR_INVALID_CONFIG,
    }
}

/// Fallback config returned only if a preset constructor were to panic (it
/// cannot in practice). Zero tags select single-scale ChESS with no image
/// refiner, the canonical ring, no upscaling, and a zero threshold.
pub(crate) fn zeroed_config() -> cc_config {
    cc_config {
        strategy: CC_STRATEGY_CHESS,
        threshold: 0.0,
        nms_radius: 0,
        min_cluster_size: 0,
        refiner: CC_IMAGE_REFINER_NONE,
        orientation_method: CC_ORIENTATION_RING_FIT,
        multiscale: 0,
        merge_radius: 0.0,
        upscale_factor: 0,
        chess_ring: CC_CHESS_RING_CANONICAL,
        on_refiner_reject: CC_ON_REFINER_REJECT_DROP,
        pyramid_levels: 0,
        refiner_radius: 0,
    }
}
