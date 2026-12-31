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

// The C ABI offers the Radon detector and the deprecated settings until 3.0.
#![allow(deprecated)]

use chess_corners::{
    ChessError, ChessRing, CornerDescriptor, DetectionStrategy, DetectorConfig, ImageRefiner,
    MultiscaleConfig, NoiseLevel, OnRefinerReject, OrientationMethod, PeakFitMode, RadonConfig,
    SaddlePointConfig, Uncertainty, UpscaleConfig,
};

use crate::{
    cc_axis, cc_chess_ring_t, cc_config, cc_corner, cc_covariance, cc_image_refiner_t,
    cc_on_refiner_reject_t, cc_peak_fit_t, cc_status, cc_uncertainty_t, CC_CHESS_RING_BROAD,
    CC_CHESS_RING_CANONICAL, CC_IMAGE_REFINER_NONE, CC_IMAGE_REFINER_SADDLE_POINT,
    CC_ON_REFINER_REJECT_DROP, CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS, CC_ORIENTATION_DISK_FIT,
    CC_ORIENTATION_NONE, CC_ORIENTATION_RING_FIT, CC_PEAK_FIT_GAUSSIAN, CC_PEAK_FIT_PARABOLIC,
    CC_STRATEGY_CHESS, CC_STRATEGY_RADON, CC_UNCERTAINTY_OFF, CC_UNCERTAINTY_PROPAGATED,
};

/// Convert a flat [`cc_config`] into a facade [`DetectorConfig`].
///
/// The flat config carries every `DetectorConfig` knob except the ones
/// [`cc_config`] documents as fixed. Fields that do not apply are ignored:
/// those of the other strategy (`chess_ring` under Radon; the Radon geometry
/// under ChESS), `pyramid_levels` without `multiscale`, and `refiner_radius`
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

    // The noise level is read only under `CC_UNCERTAINTY_PROPAGATED`; a
    // negative or non-finite σ is rejected by `Detector::new`
    // (`CC_ERR_INVALID_CONFIG`).
    let uncertainty = match cfg.uncertainty {
        CC_UNCERTAINTY_OFF => Uncertainty::Off,
        CC_UNCERTAINTY_PROPAGATED => Uncertainty::Propagated {
            noise: match cfg.has_noise_sigma {
                0 => NoiseLevel::Estimate,
                _ => NoiseLevel::Known(cfg.noise_sigma),
            },
        },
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

    // Build the active strategy and its strategy-specific knobs. The base
    // preset supplies the correct `DetectionStrategy` variant; every field
    // the flat config exposes is then set explicitly below.
    let base = match cfg.strategy {
        CC_STRATEGY_CHESS => {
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
            DetectorConfig::chess().with_chess(|c| {
                c.ring = ring;
                c.on_refiner_reject = on_refiner_reject;
            })
        }
        // Radon has no ring; the `chess_ring` tag is ignored here.
        CC_STRATEGY_RADON => {
            let peak_fit = match cfg.peak_fit {
                CC_PEAK_FIT_PARABOLIC => PeakFitMode::Parabolic,
                CC_PEAK_FIT_GAUSSIAN => PeakFitMode::Gaussian,
                _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
            };
            DetectorConfig::radon().with_radon(|r| {
                r.ray_radius = cfg.ray_radius;
                r.image_upsample = cfg.image_upsample;
                r.response_blur_radius = cfg.response_blur_radius;
                r.peak_fit = peak_fit;
            })
        }
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };

    // `multiscale` switches on the strategy's preset pyramid; `pyramid_levels`
    // changes its number of levels.
    let multiscale = match (
        cfg.multiscale != 0,
        cfg.pyramid_levels,
        preset_pyramid(&base.strategy),
    ) {
        (false, _, _) => MultiscaleConfig::SingleScale,
        (true, 0, preset) => preset,
        (
            true,
            2..,
            MultiscaleConfig::Pyramid {
                min_size,
                refinement_radius,
                ..
            },
        ) => {
            let levels =
                u8::try_from(cfg.pyramid_levels).map_err(|_| cc_status::CC_ERR_INVALID_CONFIG)?;
            MultiscaleConfig::pyramid(levels, min_size, refinement_radius)
        }
        _ => return Err(cc_status::CC_ERR_INVALID_CONFIG),
    };
    let mut base = base
        .with_threshold(cfg.threshold)
        .with_multiscale(multiscale)
        .with_upscale(upscale)
        .with_merge_radius(cfg.merge_radius)
        .with_uncertainty(uncertainty)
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

/// The pyramid `cc_config::multiscale` selects for `strategy` when
/// `cc_config::pyramid_levels` is `0`.
fn preset_pyramid(strategy: &DetectionStrategy) -> MultiscaleConfig {
    match strategy {
        DetectionStrategy::Radon(_) => DetectorConfig::radon_multiscale().multiscale,
        _ => MultiscaleConfig::pyramid_default(),
    }
}

/// Flatten a facade [`DetectorConfig`] into a [`cc_config`].
///
/// Every exposed knob is carried faithfully, so a preset round-trips back
/// through [`to_detector_config`] to the original config. `pyramid_levels` and
/// `refiner_radius` stay `0` where that already selects the config's value.
/// Strategy-specific fields that do not apply to the active strategy are
/// filled with their strategy defaults so the flat struct is always fully
/// populated.
pub(crate) fn flatten(config: &DetectorConfig) -> cc_config {
    let (strategy, chess_ring, on_refiner_reject) = match config.strategy {
        DetectionStrategy::Chess(c) => (
            CC_STRATEGY_CHESS,
            chess_ring_tag(c.ring),
            on_refiner_reject_tag(c.on_refiner_reject),
        ),
        // Radon has no ring and never drops a corner; report the default
        // tags (ignored for Radon on the round-trip back).
        DetectionStrategy::Radon(_) => (
            CC_STRATEGY_RADON,
            CC_CHESS_RING_CANONICAL,
            CC_ON_REFINER_REJECT_DROP,
        ),
        _ => (
            CC_STRATEGY_CHESS,
            CC_CHESS_RING_CANONICAL,
            CC_ON_REFINER_REJECT_DROP,
        ),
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
    // Radon geometry: from the active `RadonConfig`, else its defaults so a
    // ChESS config still flattens to a fully-populated struct.
    let radon = match config.strategy {
        DetectionStrategy::Radon(r) => r,
        _ => RadonConfig::default(),
    };
    let (multiscale, pyramid_levels) = match config.multiscale {
        MultiscaleConfig::SingleScale => (0, 0),
        pyramid if pyramid == preset_pyramid(&config.strategy) => (1, 0),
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
    let (uncertainty, has_noise_sigma, noise_sigma): (cc_uncertainty_t, u32, f32) =
        match config.uncertainty {
            Uncertainty::Off => (CC_UNCERTAINTY_OFF, 0, 0.0),
            Uncertainty::Propagated {
                noise: NoiseLevel::Estimate,
            } => (CC_UNCERTAINTY_PROPAGATED, 0, 0.0),
            Uncertainty::Propagated {
                noise: NoiseLevel::Known(sigma),
            } => (CC_UNCERTAINTY_PROPAGATED, 1, sigma),
            // A variant without a C encoding is a bug, never mapped to
            // another one (the presets trap the panic).
            other => panic!("uncertainty {other:?} has no C encoding"),
        };
    let upscale_factor = match config.upscale {
        UpscaleConfig::Disabled => 0,
        UpscaleConfig::Fixed(k) => k,
        // Future variants have no flat factor; report the off-state.
        _ => 0,
    };
    cc_config {
        strategy,
        threshold: config.threshold,
        nms_radius: config.detection.nms_radius,
        min_cluster_size: config.detection.min_cluster_size,
        refiner,
        orientation_method,
        multiscale,
        merge_radius: config.merge_radius,
        upscale_factor,
        chess_ring,
        ray_radius: radon.ray_radius,
        image_upsample: radon.image_upsample,
        response_blur_radius: radon.response_blur_radius,
        peak_fit: peak_fit_tag(radon.peak_fit),
        has_noise_sigma,
        noise_sigma,
        uncertainty,
        on_refiner_reject,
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

fn peak_fit_tag(mode: PeakFitMode) -> cc_peak_fit_t {
    match mode {
        PeakFitMode::Parabolic => CC_PEAK_FIT_PARABOLIC,
        PeakFitMode::Gaussian => CC_PEAK_FIT_GAUSSIAN,
        // Future variants have no flat tag; fall back to the Radon default.
        _ => CC_PEAK_FIT_GAUSSIAN,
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
    let (position_covariance, has_position_covariance) = match corner.position_covariance {
        Some(c) => (
            cc_covariance {
                xx: c.xx,
                xy: c.xy,
                yy: c.yy,
            },
            1,
        ),
        None => (
            cc_covariance {
                xx: 0.0,
                xy: 0.0,
                yy: 0.0,
            },
            0,
        ),
    };
    cc_corner {
        x: corner.x,
        y: corner.y,
        response: corner.response,
        axes,
        position_covariance,
        has_orientation,
        has_position_covariance,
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
/// refiner, the canonical ring, no upscaling, and a zero threshold, and
/// `CC_UNCERTAINTY_OFF`. The Radon geometry fields carry
/// harmless defaults (ignored under the ChESS strategy).
pub(crate) fn zeroed_config() -> cc_config {
    let radon = RadonConfig::default();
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
        ray_radius: radon.ray_radius,
        image_upsample: radon.image_upsample,
        response_blur_radius: radon.response_blur_radius,
        peak_fit: peak_fit_tag(radon.peak_fit),
        has_noise_sigma: 0,
        noise_sigma: 0.0,
        uncertainty: CC_UNCERTAINTY_OFF,
        on_refiner_reject: CC_ON_REFINER_REJECT_DROP,
        pyramid_levels: 0,
        refiner_radius: 0,
    }
}
