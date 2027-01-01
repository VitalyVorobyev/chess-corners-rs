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

use chess_corners::{
    ChessError, CornerDescriptor, DetectorConfig, ImageRefiner, OnReject, OrientationMethod,
    SaddlePoint, SearchScale,
};

use crate::{
    cc_axis, cc_config, cc_corner, cc_status, CC_IMAGE_REFINER_NONE, CC_IMAGE_REFINER_SADDLE_POINT,
    CC_ON_REJECT_DROP, CC_ON_REJECT_KEEP_CENTER_OF_MASS, CC_ORIENTATION_DISK_FIT,
    CC_ORIENTATION_NONE, CC_ORIENTATION_RING_FIT, CC_SCALE_DOUBLE, CC_SCALE_FULL, CC_SCALE_HALF,
    CC_SCALE_QUADRUPLE, CC_SCALE_TRIPLE,
};

/// Convert a [`cc_config`] into a facade [`DetectorConfig`].
///
/// An unknown tag is [`cc_status::CC_ERR_INVALID_CONFIG`]. `Detector::new` checks
/// the numbers (see [`map_error`]).
pub(crate) fn to_detector_config(cfg: &cc_config) -> Result<DetectorConfig, cc_status> {
    let scale = match cfg.scale {
        CC_SCALE_HALF => SearchScale::Half,
        CC_SCALE_FULL => SearchScale::Full,
        CC_SCALE_DOUBLE => SearchScale::Double,
        CC_SCALE_TRIPLE => SearchScale::Triple,
        CC_SCALE_QUADRUPLE => SearchScale::Quadruple,
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };
    let on_reject = match cfg.on_reject {
        CC_ON_REJECT_DROP => OnReject::Drop,
        CC_ON_REJECT_KEEP_CENTER_OF_MASS => OnReject::KeepCenterOfMass,
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };
    let mut config = DetectorConfig::default()
        .with_threshold(cfg.threshold)
        .with_scale(scale);
    config.refiner = match cfg.refiner {
        CC_IMAGE_REFINER_NONE => None,
        CC_IMAGE_REFINER_SADDLE_POINT => {
            let radius =
                i32::try_from(cfg.refiner_radius).map_err(|_| cc_status::CC_ERR_INVALID_CONFIG)?;
            Some(SaddlePoint::new(radius).with_on_reject(on_reject).into())
        }
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };
    config.orientation = match cfg.orientation {
        CC_ORIENTATION_RING_FIT => Some(OrientationMethod::RingFit),
        CC_ORIENTATION_DISK_FIT => Some(OrientationMethod::DiskFit),
        CC_ORIENTATION_NONE => None,
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };
    Ok(config)
}

/// Flatten a facade [`DetectorConfig`] into a [`cc_config`].
///
/// # Panics
///
/// For a variant of the facade without a C encoding, which is never mapped to
/// another one.
pub(crate) fn flatten(config: &DetectorConfig) -> cc_config {
    let (refiner, refiner_radius, on_reject) = match config.refiner {
        None => (CC_IMAGE_REFINER_NONE, 0, CC_ON_REJECT_DROP),
        Some(ImageRefiner::SaddlePoint(refiner)) => (
            CC_IMAGE_REFINER_SADDLE_POINT,
            refiner.radius.unsigned_abs(),
            match refiner.on_reject {
                OnReject::Drop => CC_ON_REJECT_DROP,
                OnReject::KeepCenterOfMass => CC_ON_REJECT_KEEP_CENTER_OF_MASS,
                other => panic!("{other:?} has no C encoding"),
            },
        ),
        Some(other) => panic!("{other:?} has no C encoding"),
    };
    cc_config {
        threshold: config.threshold,
        scale: match config.scale {
            SearchScale::Half => CC_SCALE_HALF,
            SearchScale::Full => CC_SCALE_FULL,
            SearchScale::Double => CC_SCALE_DOUBLE,
            SearchScale::Triple => CC_SCALE_TRIPLE,
            SearchScale::Quadruple => CC_SCALE_QUADRUPLE,
            other => panic!("{other:?} has no C encoding"),
        },
        refiner,
        refiner_radius,
        on_reject,
        orientation: match config.orientation {
            Some(OrientationMethod::RingFit) => CC_ORIENTATION_RING_FIT,
            Some(OrientationMethod::DiskFit) => CC_ORIENTATION_DISK_FIT,
            None => CC_ORIENTATION_NONE,
            Some(other) => panic!("{other:?} has no C encoding"),
        },
    }
}

/// A config that [`to_detector_config`] rejects, because no scale tag is zero.
pub(crate) const INVALID_CONFIG: cc_config = cc_config {
    threshold: 0.0,
    scale: 0,
    refiner: 0,
    refiner_radius: 0,
    on_reject: 0,
    orientation: 0,
};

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
        ChessError::DimensionMismatch { .. } | ChessError::ImageTooLarge { .. } => {
            cc_status::CC_ERR_DIMENSION_MISMATCH
        }
        _ => cc_status::CC_ERR_INVALID_CONFIG,
    }
}
