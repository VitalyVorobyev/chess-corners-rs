//! Stable C ABI for the `chess_corners` detector facade.
//!
//! This crate is a thin marshalling layer; it owns no detection logic. It
//! exposes a flat, C-fillable configuration struct, a self-contained detect
//! entry point, a detector handle that keeps its buffers between images, and
//! an explicit allocate/free pair for the returned corner array.
//!
//! # Ownership
//!
//! Every detect function allocates the corner array; the caller must release it
//! with `cc_result_free`. A `cc_detector` belongs to the caller until
//! `cc_detector_destroy`. The library frees exactly what it allocated, so
//! the corner array never crosses an allocator boundary. Pointers returned
//! by `cc_status_str` are static and must not be freed.
//!
//! # Reentrancy and panic-safety
//!
//! There is no global mutable state, so calls are reentrant. A `cc_detector`
//! serves one thread at a time; different handles are independent. Every entry point that runs detection traps panics at the
//! boundary and reports `cc_status::CC_ERR_PANIC` rather than unwinding
//! across FFI (which would be undefined behaviour).
//!
//! # ABI version
//!
//! `cc_abi_version` returns a manually bumped integer that a C/C++ header
//! can check against its own expectation to detect a header/library
//! mismatch.

// The C ABI offers the Radon detector and the deprecated settings until 3.0.
#![allow(deprecated)]
// Justified: the C ABI surface uses C-style `cc_*` type names (structs,
// enums, typedefs) to match the generated header and the wider C/C++
// naming convention consumers expect, rather than Rust's `CamelCase`.
#![allow(non_camel_case_types)]
#![deny(unsafe_op_in_unsafe_fn)]

mod convert;

use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use chess_corners::{Detector, DetectorConfig, MultiscaleConfig, Roi};

// ─── Enum-tag typedefs ──────────────────────────────────────────────────
//
// These tags are written by C, so they are plain `u32` typedefs with named
// constants rather than Rust enums: loading an out-of-range Rust enum
// discriminant from C-filled memory would be undefined behaviour. The
// conversion layer validates each tag and rejects unknown values.

/// Detector strategy tag stored in `cc_config::strategy`.
pub type cc_strategy_t = u32;
/// ChESS kernel detector.
pub const CC_STRATEGY_CHESS: cc_strategy_t = 0;
/// Whole-image Radon detector. Deprecated: use `cc_config_thorough()`;
/// <https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector>
/// says what to set for small squares.
pub const CC_STRATEGY_RADON: cc_strategy_t = 1;

/// Image-refiner tag stored in `cc_config::refiner`.
///
/// The detector places its corners at the center of mass of its response; an
/// image refiner refines them on the input image. `cc_config::refiner_radius`
/// sets its window; the rest of its tuning keeps the library defaults.
pub type cc_image_refiner_t = u32;
/// No image refiner (the zero-initialised value).
pub const CC_IMAGE_REFINER_NONE: cc_image_refiner_t = 0;
/// Saddle-point refiner. It replaces the center of mass, starts
/// from the integer peak and drops a corner it rejects (unless
/// `cc_config::on_refiner_reject` keeps it). Under the deprecated
/// `CC_STRATEGY_RADON` it starts from the peak fit, and a corner whose refinement does not
/// converge keeps its peak-fit position and covariance.
pub const CC_IMAGE_REFINER_SADDLE_POINT: cc_image_refiner_t = 1;

/// Orientation-fit tag stored in `cc_config::orientation_method`.
pub type cc_orientation_method_t = u32;
/// 16-sample ring Gauss-Newton fit (the default).
pub const CC_ORIENTATION_RING_FIT: cc_orientation_method_t = 0;
/// Fit to every pixel within 5.5 or 8 px of the corner: more accurate than the
/// ring fit on overexposed or skewed corners, at several times the cost.
pub const CC_ORIENTATION_DISK_FIT: cc_orientation_method_t = 1;
/// Skip the per-corner orientation fit. Detected corners then have
/// `cc_corner::has_orientation == 0` and a zeroed `axes` array.
pub const CC_ORIENTATION_NONE: cc_orientation_method_t = 2;

/// Position-uncertainty tag stored in `cc_config::uncertainty`.
///
/// Deprecated, with everything that serves it (`cc_covariance`, the
/// covariance and noise fields, `cc_estimate_noise_sigma_u8`): the position
/// covariance does not tell accurate corners from inaccurate ones. Use one
/// constant: the localization error of the saddle-point refiner is about
/// 0.05 px per axis on real images. Reprojection residuals are larger; take
/// their scale from your own fit.
pub type cc_uncertainty_t = u32;
/// No position covariance and no noise estimate: every corner has
/// `has_position_covariance == 0`. The default: every preset
/// (`cc_config_default()` and the strategy presets) and a zero-initialised
/// `cc_config` select it. `has_noise_sigma` and `noise_sigma` are not read.
pub const CC_UNCERTAINTY_OFF: cc_uncertainty_t = 0;
/// Every corner whose localizer supports it reports a position covariance:
/// image noise propagated through the localizer plus its systematic error.
/// The noise level comes from `cc_config::has_noise_sigma` /
/// `cc_config::noise_sigma`. Positions are identical to
/// `CC_UNCERTAINTY_OFF`. Deprecated, see `cc_uncertainty_t`.
pub const CC_UNCERTAINTY_PROPAGATED: cc_uncertainty_t = 1;

/// ChESS sampling-ring tag stored in `cc_config::chess_ring`.
///
/// Deprecated: 3.0 keeps the canonical ring only. For blurred boards lower the
/// threshold instead.
pub type cc_chess_ring_t = u32;
/// Paper-default radius-5 ring (16 samples).
pub const CC_CHESS_RING_CANONICAL: cc_chess_ring_t = 0;
/// Radius-10 ring: a larger support window that samples farther from
/// the candidate centre. Deprecated, see `cc_chess_ring_t`.
pub const CC_CHESS_RING_BROAD: cc_chess_ring_t = 1;

/// What a ChESS detection does with a corner the image refiner rejects or
/// does not converge on, stored in `cc_config::on_refiner_reject`.
///
/// Applies to the ChESS strategy with an image refiner only; ignored
/// otherwise.
pub type cc_on_refiner_reject_t = u32;
/// Drop a rejected corner and keep a non-converged one at its integer-grid
/// fit (the zero-initialised value).
pub const CC_ON_REFINER_REJECT_DROP: cc_on_refiner_reject_t = 0;
/// Give either corner the ChESS center-of-mass position, with that
/// localizer's position covariance.
pub const CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS: cc_on_refiner_reject_t = 1;

/// Radon subpixel peak-fit tag stored in `cc_config::peak_fit`.
///
/// Applies to the Radon strategy only; ignored when `strategy` is
/// `CC_STRATEGY_CHESS`. Deprecated with it, see `CC_STRATEGY_RADON`.
pub type cc_peak_fit_t = u32;
/// Parabolic fit on the raw response values.
pub const CC_PEAK_FIT_PARABOLIC: cc_peak_fit_t = 0;
/// Parabolic fit on `log(response)` (Gaussian peak). The Radon default.
pub const CC_PEAK_FIT_GAUSSIAN: cc_peak_fit_t = 1;

// ─── Result types (library writes, C reads) ─────────────────────────────

/// One local grid-axis direction with the standard error of its fit.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cc_axis {
    /// Axis direction in radians.
    pub angle: f32,
    /// Residual-based least-squares standard error of the axis fit, in
    /// radians. A fit-quality score for ranking and gating axes (larger is
    /// less reliable, π is no information), not a calibrated error bound:
    /// the deterministic bias of the fit is not in it. It ignores the noise
    /// level and `cc_uncertainty_t`.
    pub fit_std_error: f32,
}

/// Symmetric 2×2 covariance of a corner position, in px². Deprecated, see
/// `cc_uncertainty_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cc_covariance {
    /// Variance of x.
    pub xx: f32,
    /// Covariance of x and y.
    pub xy: f32,
    /// Variance of y.
    pub yy: f32,
}

/// One detected chessboard corner in full-resolution image pixels.
///
/// The two axes follow the joint polarity convention of the Rust
/// `CornerDescriptor`: `axes[0].angle` lies in `[0, π)` and `axes[1].angle`
/// in `(axes[0].angle, axes[0].angle + π)`, with the CCW arc between them
/// covering a dark sector of the corner.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cc_corner {
    /// Subpixel x position.
    pub x: f32,
    /// Subpixel y position.
    pub y: f32,
    /// Raw, unnormalized detector response at the peak.
    pub response: f32,
    /// The two local grid-axis directions. Valid only when
    /// `has_orientation` is `1`; zeroed otherwise.
    pub axes: [cc_axis; 2],
    /// Covariance of `(x, y)` in px²: first-order scatter due to white
    /// pixel noise plus the localizer's systematic error (the Rust
    /// `Corner::position_covariance` documents the model). Valid only
    /// when `has_position_covariance` is `1`; zeroed otherwise. Deprecated,
    /// see `cc_uncertainty_t`.
    pub position_covariance: cc_covariance,
    /// `1` when `axes` holds a fitted orientation, `0` when the
    /// orientation fit was skipped (`CC_ORIENTATION_NONE`) and `axes`
    /// is zeroed.
    pub has_orientation: u8,
    /// `1` when `position_covariance` is set. Under
    /// `CC_UNCERTAINTY_PROPAGATED` every localizer reports one (a ChESS
    /// saddle-point refinement only when it converged), except that on
    /// upscaled input (`upscale_factor` other than `0`) only an image
    /// refiner does. None does under `CC_UNCERTAINTY_OFF`. Deprecated, see
    /// `cc_uncertainty_t`.
    pub has_position_covariance: u8,
}

/// Owned array of detected corners returned by a detect function, with the
/// image noise level behind their position covariances.
///
/// The library allocates `corners`; release it with `cc_result_free`.
#[repr(C)]
#[derive(Debug)]
pub struct cc_result {
    /// Pointer to `len` corners. May be null when `len == 0`.
    pub corners: *mut cc_corner,
    /// Number of corners pointed to by `corners`.
    pub len: usize,
    /// `1` when `noise_sigma` is set: at least one corner has a position
    /// covariance. `0` under `CC_UNCERTAINTY_OFF`, on upscaled input
    /// without an image refiner, or when the noise estimate declined.
    /// Deprecated, see `cc_uncertainty_t`.
    pub has_noise_sigma: u32,
    /// Image noise σ in gray levels the corners' position covariances were
    /// computed with: `cc_config::noise_sigma` when supplied, otherwise the
    /// per-image estimate (what `cc_estimate_noise_sigma_u8` returns for the
    /// same image). `0` when `has_noise_sigma` is `0`. Deprecated, see
    /// `cc_uncertainty_t`.
    pub noise_sigma: f32,
}

// ─── Flat configuration (C writes) ──────────────────────────────────────

/// Flat, C-fillable detector configuration.
///
/// Construct one with a preset (`cc_config_default`, `cc_config_chess`, …)
/// and tweak the exposed fields. Every `DetectorConfig` knob is
/// representable here except some that keep their library defaults: the
/// localizers' tuning, the saddle-point refiner's acceptance limits, and the
/// pyramid's minimum level size and refinement radius. A zero-initialised
/// `refiner` is `CC_IMAGE_REFINER_NONE`.
///
/// Fields that do not apply to the active `strategy` are ignored. A field
/// marked deprecated goes in 3.0; leave it at the value of the preset.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cc_config {
    /// One of the `CC_STRATEGY_*` constants.
    pub strategy: cc_strategy_t,
    /// Acceptance threshold, finite and `>= 0`. ChESS reads it as an
    /// absolute response floor; Radon as a fraction (at most `1`) of the
    /// per-frame maximum.
    pub threshold: f32,
    /// Non-maximum-suppression half-radius in working-resolution pixels.
    /// Deprecated: 3.0 fixes it at 2.
    pub nms_radius: u32,
    /// Minimum positive-response neighbours required to accept a candidate:
    /// at most the `(2·nms_radius + 1)² − 1` the window holds.
    /// Deprecated: 3.0 fixes it at 2.
    pub min_cluster_size: u32,
    /// One of the `CC_IMAGE_REFINER_*` constants.
    pub refiner: cc_image_refiner_t,
    /// One of the `CC_ORIENTATION_*` constants.
    pub orientation_method: cc_orientation_method_t,
    /// `0` runs single-scale detection; any non-zero value enables
    /// coarse-to-fine detection on a pyramid of `pyramid_levels` levels.
    /// Start from `cc_config_fast()`, which has it on with two levels.
    pub multiscale: u32,
    /// Cross-level duplicate-suppression radius in base-image pixels.
    /// After coarse-level seeds are refined into the base image, refined
    /// positions within this radius are merged into one output corner.
    /// Finite and `>= 0`; `0` turns merging off. Deprecated: 3.0 fixes it at 3 px.
    pub merge_radius: f32,
    /// Pre-pipeline integer upscale factor. `0` disables upscaling (the
    /// explicit off-state); `2`, `3`, or `4` upscale by that factor before
    /// detection. Any other value (including `1`) is rejected with
    /// `CC_ERR_UPSCALE`. Output coordinates are rescaled back to the input
    /// pixel frame.
    pub upscale_factor: u32,
    /// One of the `CC_CHESS_RING_*` constants. Applies to the ChESS
    /// strategy only. Deprecated, see `cc_chess_ring_t`.
    pub chess_ring: cc_chess_ring_t,
    /// Radon ray half-length in working-resolution pixels (ray has
    /// `2·ray_radius + 1` samples). Applies to the Radon strategy only;
    /// ignored for ChESS. Clamped to at least `1` by the core detector.
    /// Deprecated, see `CC_STRATEGY_RADON`.
    pub ray_radius: u32,
    /// Radon image-level supersampling factor applied before ray
    /// integration (`1` or `2`). Applies to the Radon strategy only;
    /// ignored for ChESS. Values `≥ 3` are clamped to `2`. Deprecated, see
    /// `CC_STRATEGY_RADON`.
    pub image_upsample: u32,
    /// Half-size of the box blur applied to the Radon response map (`0`
    /// disables it). Applies to the Radon strategy only; ignored for ChESS.
    /// Deprecated, see `CC_STRATEGY_RADON`.
    pub response_blur_radius: u32,
    /// One of the `CC_PEAK_FIT_*` constants. Applies to the Radon strategy
    /// only; ignored for ChESS. Deprecated, see `CC_STRATEGY_RADON`.
    pub peak_fit: cc_peak_fit_t,
    /// The noise level of `CC_UNCERTAINTY_PROPAGATED`, which turns each
    /// corner's position covariance into px²: `0` estimates it from each
    /// image; any non-zero value uses `noise_sigma`. Read only under
    /// `CC_UNCERTAINTY_PROPAGATED`. Deprecated, see `cc_uncertainty_t`.
    pub has_noise_sigma: u32,
    /// Standard deviation of the image's pixel noise in gray levels: the
    /// total noise of the 8-bit image, rounding included, as
    /// `cc_estimate_noise_sigma_u8` measures it (finite, `>= 0`; otherwise
    /// `CC_ERR_INVALID_CONFIG`). Read only under `CC_UNCERTAINTY_PROPAGATED`
    /// when `has_noise_sigma` is non-zero. Deprecated, see
    /// `cc_uncertainty_t`.
    pub noise_sigma: f32,
    /// One of the `CC_UNCERTAINTY_*` constants (any other value is
    /// `CC_ERR_INVALID_CONFIG`). The presets and a zero-initialised config
    /// select `CC_UNCERTAINTY_OFF`. Deprecated, see `cc_uncertainty_t`.
    pub uncertainty: cc_uncertainty_t,
    /// One of the `CC_ON_REFINER_REJECT_*` constants (any other value is
    /// `CC_ERR_INVALID_CONFIG`): what a ChESS detection does with a corner
    /// the image refiner rejects or does not converge on. Applies to the
    /// ChESS strategy with an image refiner only. Every preset but
    /// `cc_config_thorough()` and a zero-initialised config select
    /// `CC_ON_REFINER_REJECT_DROP`.
    pub on_refiner_reject: cc_on_refiner_reject_t,
    /// Number of pyramid levels, the full-resolution image included. It has no
    /// effect until `multiscale` is non-zero. Then it is `2` to `255`, or `0` for the strategy's
    /// preset (three for ChESS, two for Radon). Each level halves the
    /// resolution, and detection starts on the smallest; levels whose shorter
    /// side would fall below 128 px are left out. `1` and values above `255`
    /// are `CC_ERR_INVALID_CONFIG`. Deprecated: 3.0 fixes it at 2.
    pub pyramid_levels: u32,
    /// Half-size of the saddle-point refiner's window in pixels. It has no
    /// effect while `refiner` is `CC_IMAGE_REFINER_NONE`. Otherwise it is `1`
    /// to `255`, or `0` for the refiner's default (`2`), and a larger value is
    /// `CC_ERR_INVALID_CONFIG`. The window is `2·refiner_radius + 1` pixels
    /// wide.
    pub refiner_radius: u32,
}

// ─── Status codes (library returns) ─────────────────────────────────────

/// Status returned by fallible entry points.
///
/// This is the only Rust enum in the ABI: it is produced by the library and
/// read by C, so an invalid discriminant can never be loaded from C-filled
/// memory.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum cc_status {
    /// Success.
    CC_OK = 0,
    /// A required pointer argument was null.
    CC_ERR_NULL_POINTER,
    /// The image dimensions were invalid (zero, a size in bytes that
    /// overflows `size_t`, or a row stride smaller than the width).
    CC_ERR_DIMENSION_MISMATCH,
    /// The upscale configuration was invalid.
    CC_ERR_UPSCALE,
    /// The configuration was invalid (e.g. an enum tag was out of range, a
    /// Radon threshold was above `1`, `refiner_radius` was above `255`, or a
    /// known noise σ was negative or not finite).
    CC_ERR_INVALID_CONFIG,
    /// A panic was trapped at the FFI boundary.
    CC_ERR_PANIC,
    /// The region of interest was empty (`x0 >= x1` or `y0 >= y1`).
    CC_ERR_INVALID_ROI,
}

// ─── Configuration presets ──────────────────────────────────────────────

/// Default configuration: `cc_config_balanced()`. Its `uncertainty` is
/// `CC_UNCERTAINTY_OFF`, like every preset. Start from this or another
/// preset rather than a zero-initialised `cc_config`, whose threshold and
/// NMS fields are zero.
#[no_mangle]
pub extern "C" fn cc_config_default() -> cc_config {
    config_preset(DetectorConfig::default)
}

/// ChESS seeded at half resolution: the fastest level on large images, for
/// chessboard squares of 14 px and more, ChArUco squares of 80 px and more. See
/// <https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need>
#[no_mangle]
pub extern "C" fn cc_config_fast() -> cc_config {
    config_preset(DetectorConfig::fast)
}

/// ChESS at full resolution: the default level, for chessboard squares of 7 px
/// and more, PuzzleBoard squares of 20 px and more, ChArUco squares of 40 px
/// and more.
#[no_mangle]
pub extern "C" fn cc_config_balanced() -> cc_config {
    config_preset(DetectorConfig::balanced)
}

/// ChESS at double resolution: the slowest level, for chessboard squares of
/// 5 px and more, ChArUco squares of 20 px and more. It finds smaller squares;
/// its positions are better only beside markers and dots, and on small squares.
#[no_mangle]
pub extern "C" fn cc_config_thorough() -> cc_config {
    config_preset(DetectorConfig::thorough)
}

/// The ChESS detector alone: single-scale, with no image refiner.
#[no_mangle]
pub extern "C" fn cc_config_chess() -> cc_config {
    config_preset(DetectorConfig::chess)
}

/// Three-level coarse-to-fine ChESS preset without an image refiner.
///
/// Deprecated: use `cc_config_balanced()`, or `cc_config_fast()` for
/// chessboards with squares of 14 px or more.
#[no_mangle]
pub extern "C" fn cc_config_chess_multiscale() -> cc_config {
    config_preset(|| DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default()))
}

/// Radon detector.
///
/// Deprecated: use `cc_config_thorough()`, see `CC_STRATEGY_RADON`.
#[deprecated(
    since = "2.4.0",
    note = "use cc_config_thorough(); see CC_STRATEGY_RADON"
)]
#[no_mangle]
pub extern "C" fn cc_config_radon() -> cc_config {
    config_preset(DetectorConfig::radon)
}

/// Radon seeded at half resolution.
///
/// Deprecated: use `cc_config_thorough()`, see `CC_STRATEGY_RADON`.
#[deprecated(
    since = "2.4.0",
    note = "use cc_config_thorough(); see CC_STRATEGY_RADON"
)]
#[no_mangle]
pub extern "C" fn cc_config_radon_multiscale() -> cc_config {
    config_preset(DetectorConfig::radon_multiscale)
}

/// Build a preset and flatten it, trapping the (in practice impossible)
/// panic so a preset constructor never unwinds across FFI.
fn config_preset(make: fn() -> DetectorConfig) -> cc_config {
    catch_unwind(AssertUnwindSafe(|| convert::flatten(&make())))
        .unwrap_or_else(|_| convert::zeroed_config())
}

// ─── Detection ──────────────────────────────────────────────────────────

/// Detect corners in an 8-bit, row-major grayscale image without padding
/// between the rows. For a sequence of images, or padded rows, use a
/// `cc_detector`.
///
/// On `CC_OK`, `*out` owns a heap-allocated corner array that the caller
/// must release with `cc_result_free`. On any error status `*out` is left
/// untouched.
///
/// # Safety
///
/// - `pixels` must point to at least `width * height` readable bytes.
/// - `cfg` must point to a readable `cc_config`.
/// - `out` must point to a writable `cc_result`.
#[no_mangle]
pub unsafe extern "C" fn cc_detect_u8(
    pixels: *const u8,
    width: u32,
    height: u32,
    cfg: *const cc_config,
    out: *mut cc_result,
) -> cc_status {
    // SAFETY: `AssertUnwindSafe` is sound here because a caught panic
    // discards the closure's captured state (`pixels`/`cfg`/`out` are
    // `Copy` pointers, not shared mutable references) — there is no
    // partially-mutated state left observable afterward. `detect_impl`'s
    // own pointer preconditions are documented on this function's
    // `# Safety` section and re-checked (null/dimension) before any
    // dereference, so unwinding out of this boundary and reporting
    // `CC_ERR_PANIC` is the only externally-visible effect of a panic.
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        detect_impl(pixels, width, height, cfg, out)
    })) {
        Ok(status) => status,
        Err(_) => cc_status::CC_ERR_PANIC,
    }
}

unsafe fn detect_impl(
    pixels: *const u8,
    width: u32,
    height: u32,
    cfg: *const cc_config,
    out: *mut cc_result,
) -> cc_status {
    if pixels.is_null() || cfg.is_null() || out.is_null() {
        return cc_status::CC_ERR_NULL_POINTER;
    }
    if width == 0 || height == 0 {
        return cc_status::CC_ERR_DIMENSION_MISMATCH;
    }

    // SAFETY: `cfg` is non-null (checked above) and valid per the contract.
    let cfg = unsafe { &*cfg };
    let detector_cfg = match convert::to_detector_config(cfg) {
        Ok(c) => c,
        Err(status) => return status,
    };

    let Some(len) = (width as usize).checked_mul(height as usize) else {
        return cc_status::CC_ERR_DIMENSION_MISMATCH;
    };

    // SAFETY: the caller guarantees `pixels` is valid for `width * height`
    // bytes, which equals `len`.
    let pixels = unsafe { slice::from_raw_parts(pixels, len) };

    let mut detector = match Detector::new(detector_cfg) {
        Ok(d) => d,
        Err(e) => return convert::map_error(&e),
    };
    // SAFETY: `out` is non-null (checked above) and writable per the contract.
    unsafe { write_corners(&mut detector, pixels, width, height, None, out) }
}

/// Detect in `roi`, or in the whole image, and write the result to `out`.
///
/// # Safety
///
/// `out` must be writable.
unsafe fn write_corners(
    detector: &mut Detector,
    pixels: &[u8],
    width: u32,
    height: u32,
    roi: Option<Roi>,
    out: *mut cc_result,
) -> cc_status {
    let detected = match roi {
        Some(roi) => detector.detect_u8_roi(pixels, width, height, roi),
        None => detector.detect_u8(pixels, width, height),
    };
    let corners = match detected {
        Ok(c) => c,
        Err(e) => return convert::map_error(&e),
    };
    let noise_sigma = detector.last_noise_sigma();

    // The lib allocates the array (as a `Box<[cc_corner]>`) so the matching
    // `cc_result_free` can release it with the same allocator.
    let boxed: Box<[cc_corner]> = corners.iter().map(convert::corner_to_ffi).collect();
    let out_len = boxed.len();
    let corners_ptr = Box::into_raw(boxed) as *mut cc_corner;

    // SAFETY: writable per this function's contract.
    unsafe {
        *out = cc_result {
            corners: corners_ptr,
            len: out_len,
            has_noise_sigma: u32::from(noise_sigma.is_some()),
            noise_sigma: noise_sigma.unwrap_or(0.0),
        };
    }
    cc_status::CC_OK
}

// ─── Detector handle ────────────────────────────────────────────────────

/// A detector that keeps its buffers between images.
///
/// Create it with `cc_detector_create` and release it with
/// `cc_detector_destroy`. Images may differ in size from call to call. Use a
/// handle in one thread at a time; different handles may run in parallel.
pub struct cc_detector {
    detector: Detector,
    /// The rows of an image with padding, without it.
    packed: Vec<u8>,
}

/// Create a detector from `cfg`, which is copied.
///
/// On `CC_OK`, `*out` is a handle that the caller must release with
/// `cc_detector_destroy`. On any error status `*out` is left untouched.
///
/// # Safety
///
/// - `cfg` must point to a readable `cc_config`.
/// - `out` must point to a writable pointer.
#[no_mangle]
pub unsafe extern "C" fn cc_detector_create(
    cfg: *const cc_config,
    out: *mut *mut cc_detector,
) -> cc_status {
    // SAFETY: as in `cc_detect_u8`: the closure captures only `Copy`
    // pointers, re-checked for null before any dereference.
    catch_unwind(AssertUnwindSafe(|| unsafe { create_impl(cfg, out) }))
        .unwrap_or(cc_status::CC_ERR_PANIC)
}

unsafe fn create_impl(cfg: *const cc_config, out: *mut *mut cc_detector) -> cc_status {
    if cfg.is_null() || out.is_null() {
        return cc_status::CC_ERR_NULL_POINTER;
    }
    // SAFETY: `cfg` is non-null (checked above) and valid per the contract.
    let detector = convert::to_detector_config(unsafe { &*cfg })
        .and_then(|cfg| Detector::new(cfg).map_err(|e| convert::map_error(&e)));
    let handle = match detector {
        Ok(detector) => cc_detector {
            detector,
            packed: Vec::new(),
        },
        Err(status) => return status,
    };
    // SAFETY: `out` is non-null (checked above) and writable per the contract.
    unsafe { *out = Box::into_raw(Box::new(handle)) };
    cc_status::CC_OK
}

/// Detect corners in an 8-bit, row-major grayscale image.
///
/// `stride` is the distance in bytes between the starts of two rows. `0`
/// stands for `width`: no padding. With padding, the rows are first copied
/// into a buffer of the handle.
///
/// On `CC_OK`, `*out` owns a heap-allocated corner array that the caller
/// must release with `cc_result_free`; it stays valid after the next call and
/// after `cc_detector_destroy`. On any error status `*out` is left untouched.
/// After `CC_ERR_PANIC`, destroy the handle.
///
/// # Safety
///
/// - `detector` must be a live handle that no other thread uses during the call.
/// - `pixels` must point to `height` rows of `width` readable bytes, `stride`
///   bytes apart.
/// - `out` must point to a writable `cc_result`.
#[no_mangle]
pub unsafe extern "C" fn cc_detector_detect_u8(
    detector: *mut cc_detector,
    pixels: *const u8,
    width: u32,
    height: u32,
    stride: usize,
    out: *mut cc_result,
) -> cc_status {
    // SAFETY: a caught panic can leave the handle's buffers with stale values
    // but not in an invalid state. The pointers are re-checked for null
    // before any dereference.
    catch_unwind(AssertUnwindSafe(|| unsafe {
        handle_detect_impl(detector, pixels, width, height, stride, None, out)
    }))
    .unwrap_or(cc_status::CC_ERR_PANIC)
}

/// `cc_detector_detect_u8` inside a rectangle of the image only.
///
/// Returns the corners with `x0 <= x < x1` and `y0 <= y < y1` that the whole
/// image gives, in full-image coordinates. With Radon a few can differ; the
/// section on regions of interest in the book lists the limits. The part of
/// the rectangle outside the image is ignored. An empty one (`x0 >= x1` or
/// `y0 >= y1`) is `CC_ERR_INVALID_ROI`.
///
/// # Safety
///
/// Same as `cc_detector_detect_u8`: the whole image must be readable.
#[no_mangle]
pub unsafe extern "C" fn cc_detector_detect_u8_roi(
    detector: *mut cc_detector,
    pixels: *const u8,
    width: u32,
    height: u32,
    stride: usize,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    out: *mut cc_result,
) -> cc_status {
    // SAFETY: as in `cc_detector_detect_u8`.
    catch_unwind(AssertUnwindSafe(|| {
        let [x0, y0, x1, y1] = [x0, y0, x1, y1].map(|v| v as usize);
        let Some(roi) = Roi::new(x0, y0, x1, y1) else {
            return cc_status::CC_ERR_INVALID_ROI;
        };
        unsafe { handle_detect_impl(detector, pixels, width, height, stride, Some(roi), out) }
    }))
    .unwrap_or(cc_status::CC_ERR_PANIC)
}

unsafe fn handle_detect_impl(
    detector: *mut cc_detector,
    pixels: *const u8,
    width: u32,
    height: u32,
    stride: usize,
    roi: Option<Roi>,
    out: *mut cc_result,
) -> cc_status {
    if detector.is_null() || pixels.is_null() || out.is_null() {
        return cc_status::CC_ERR_NULL_POINTER;
    }
    let (w, h) = (width as usize, height as usize);
    let stride = if stride == 0 { w } else { stride };
    // The bytes from the first pixel to the last.
    let len = h
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(stride)?.checked_add(w))
        .filter(|&len| len <= isize::MAX as usize);
    let Some(len) = len.filter(|_| w > 0 && stride >= w) else {
        return cc_status::CC_ERR_DIMENSION_MISMATCH;
    };

    // SAFETY: non-null (checked above), live and unshared per the contract.
    let cc_detector { detector, packed } = unsafe { &mut *detector };
    let image = if stride == w {
        // SAFETY: the rows are contiguous, `len` readable bytes in all.
        unsafe { slice::from_raw_parts(pixels, len) }
    } else {
        packed.clear();
        for y in 0..h {
            // SAFETY: row `y` has `w` readable bytes, and its offset is below
            // `len`, which fits `isize`.
            packed.extend_from_slice(unsafe { slice::from_raw_parts(pixels.add(y * stride), w) });
        }
        packed
    };
    // SAFETY: `out` is non-null (checked above) and writable per the contract.
    unsafe { write_corners(detector, image, width, height, roi, out) }
}

/// Release a detector. Null-safe. Results it returned stay valid.
///
/// # Safety
///
/// `detector` must be null, or a handle from `cc_detector_create` that is not
/// yet destroyed and that no thread uses.
#[no_mangle]
pub unsafe extern "C" fn cc_detector_destroy(detector: *mut cc_detector) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !detector.is_null() {
            // SAFETY: the handle came from `Box::into_raw` in
            // `cc_detector_create` and is released once per the contract.
            drop(unsafe { Box::from_raw(detector) });
        }
    }));
}

// ─── Results ────────────────────────────────────────────────────────────

/// Release a `cc_result` previously written by a detect function.
///
/// Null-safe and idempotent: after the call `r->corners` is null and
/// `r->len`, `r->has_noise_sigma` and `r->noise_sigma` are zero.
///
/// # Safety
///
/// `r` must be null, or point to a `cc_result` previously written by a
/// detect function and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn cc_result_free(r: *mut cc_result) {
    // Dropping a `Box<[cc_corner]>` of plain data cannot panic, but trap
    // anyway so this function can never unwind across FFI.
    //
    // SAFETY: `AssertUnwindSafe` is sound because `free_impl` only
    // consumes the raw pointer `r` (itself `Copy`) and never leaves
    // shared mutable state half-updated before a possible panic point —
    // it either fully nulls out `*r` or (on an unexpected panic from the
    // infallible `Box::from_raw`/`drop`) the caller never touches `*r`
    // again per this function's `# Safety` contract. `free_impl`'s own
    // pointer preconditions are documented above and re-checked
    // (null-safety) before any dereference.
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe { free_impl(r) }));
}

unsafe fn free_impl(r: *mut cc_result) {
    if r.is_null() {
        return;
    }
    // SAFETY: `r` is non-null (checked above) and valid per the contract.
    let result = unsafe { &mut *r };
    if !result.corners.is_null() && result.len != 0 {
        let fat = ptr::slice_from_raw_parts_mut(result.corners, result.len);
        // SAFETY: `corners`/`len` describe a `Box<[cc_corner]>` produced by
        // `write_corners`; reconstruct that exact box and drop it.
        drop(unsafe { Box::from_raw(fat) });
    }
    result.corners = ptr::null_mut();
    result.len = 0;
    result.has_noise_sigma = 0;
    result.noise_sigma = 0.0;
}

// ─── Noise estimate ─────────────────────────────────────────────────────

/// Estimate the standard deviation of the pixel noise of an 8-bit,
/// row-major grayscale image, in gray levels: the per-image estimate
/// `cc_detect_u8` uses to express position covariances when
/// `cc_config::has_noise_sigma` is `0`.
///
/// On `CC_OK`, `*out_has_sigma` is `1` and `*out_sigma` holds the estimate,
/// or `*out_has_sigma` is `0` (and `*out_sigma` is `0`) when the image is
/// smaller than 4×4 or has too few structure-free areas for an estimate.
/// On any error status the outputs are left untouched.
///
/// Deprecated, see `cc_uncertainty_t`.
///
/// # Safety
///
/// - `pixels` must point to at least `width * height` readable bytes.
/// - `out_sigma` and `out_has_sigma` must point to writable values.
#[deprecated(
    since = "2.3.0",
    note = "it serves only the deprecated position covariance, see cc_uncertainty_t"
)]
#[no_mangle]
pub unsafe extern "C" fn cc_estimate_noise_sigma_u8(
    pixels: *const u8,
    width: u32,
    height: u32,
    out_sigma: *mut f32,
    out_has_sigma: *mut u32,
) -> cc_status {
    // SAFETY: as in `cc_detect_u8` — the closure captures only `Copy`
    // pointers, re-checked for null before any dereference, so a caught
    // panic leaves no partially-mutated state observable.
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        noise_impl(pixels, width, height, out_sigma, out_has_sigma)
    })) {
        Ok(status) => status,
        Err(_) => cc_status::CC_ERR_PANIC,
    }
}

unsafe fn noise_impl(
    pixels: *const u8,
    width: u32,
    height: u32,
    out_sigma: *mut f32,
    out_has_sigma: *mut u32,
) -> cc_status {
    if pixels.is_null() || out_sigma.is_null() || out_has_sigma.is_null() {
        return cc_status::CC_ERR_NULL_POINTER;
    }
    if width == 0 || height == 0 {
        return cc_status::CC_ERR_DIMENSION_MISMATCH;
    }
    let Some(len) = (width as usize).checked_mul(height as usize) else {
        return cc_status::CC_ERR_DIMENSION_MISMATCH;
    };
    // SAFETY: the caller guarantees `pixels` is valid for `width * height`
    // bytes, which equals `len`.
    let pixels = unsafe { slice::from_raw_parts(pixels, len) };
    let sigma = match chess_corners::estimate_noise_sigma_u8(pixels, width, height) {
        Ok(s) => s,
        Err(e) => return convert::map_error(&e),
    };
    // SAFETY: both outputs are non-null (checked above) and writable per
    // the contract.
    unsafe {
        *out_sigma = sigma.unwrap_or(0.0);
        *out_has_sigma = u32::from(sigma.is_some());
    }
    cc_status::CC_OK
}

// ─── Introspection ──────────────────────────────────────────────────────

/// Human-readable, static description of a status code.
///
/// The returned pointer is a static, NUL-terminated string and must not be
/// freed. `status` must be a value previously returned by this library.
#[no_mangle]
pub extern "C" fn cc_status_str(status: cc_status) -> *const c_char {
    let bytes: &[u8] = match status {
        cc_status::CC_OK => b"ok\0",
        cc_status::CC_ERR_NULL_POINTER => b"null pointer argument\0",
        cc_status::CC_ERR_DIMENSION_MISMATCH => b"invalid image dimensions\0",
        cc_status::CC_ERR_UPSCALE => b"invalid upscale configuration\0",
        cc_status::CC_ERR_INVALID_CONFIG => b"invalid configuration\0",
        cc_status::CC_ERR_PANIC => b"internal panic trapped at the FFI boundary\0",
        cc_status::CC_ERR_INVALID_ROI => b"empty region of interest\0",
    };
    bytes.as_ptr().cast()
}

/// ABI version of this library. Bumped manually on any breaking ABI change.
#[no_mangle]
pub extern "C" fn cc_abi_version() -> u32 {
    10
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every C preset, the default included, is the Rust config of its name.
    #[test]
    fn presets_are_the_rust_presets() {
        let chess_pyramid =
            || DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default());
        let presets: [(&str, cc_config, DetectorConfig); 8] = [
            ("default", cc_config_default(), DetectorConfig::default()),
            ("fast", cc_config_fast(), DetectorConfig::fast()),
            ("balanced", cc_config_balanced(), DetectorConfig::balanced()),
            ("thorough", cc_config_thorough(), DetectorConfig::thorough()),
            ("chess", cc_config_chess(), DetectorConfig::chess()),
            (
                "chess_multiscale",
                cc_config_chess_multiscale(),
                chess_pyramid(),
            ),
            ("radon", cc_config_radon(), DetectorConfig::radon()),
            (
                "radon_multiscale",
                cc_config_radon_multiscale(),
                DetectorConfig::radon_multiscale(),
            ),
        ];
        for (name, flat, rust) in presets {
            assert_eq!(convert::to_detector_config(&flat), Ok(rust), "{name}");
        }
    }

    /// The two fields are `0` wherever that already selects the value.
    #[test]
    fn presets_leave_default_levels_and_radius_at_zero() {
        for (cfg, levels, radius) in [
            (cc_config_default(), 0, 3),
            (cc_config_fast(), 2, 3),
            (cc_config_balanced(), 0, 3),
            (cc_config_thorough(), 0, 0),
            (cc_config_chess(), 0, 0),
            (cc_config_chess_multiscale(), 0, 0),
            (cc_config_radon(), 0, 0),
            (cc_config_radon_multiscale(), 0, 0),
        ] {
            assert_eq!((cfg.pyramid_levels, cfg.refiner_radius), (levels, radius));
        }
    }

    /// Every combination of the `multiscale` switch and `pyramid_levels`.
    #[test]
    fn pyramid_levels_apply_when_multiscale_is_on() {
        let pyramid = |levels| Ok(MultiscaleConfig::pyramid(levels, 128, 3));
        let invalid = Err(cc_status::CC_ERR_INVALID_CONFIG);
        for (base, preset_levels) in [(cc_config_chess(), 3), (cc_config_radon(), 2)] {
            for (multiscale, pyramid_levels, expected) in [
                (0, 0, Ok(MultiscaleConfig::SingleScale)),
                (0, 1, Ok(MultiscaleConfig::SingleScale)),
                (0, 2, Ok(MultiscaleConfig::SingleScale)),
                (0, u32::MAX, Ok(MultiscaleConfig::SingleScale)),
                (1, 0, pyramid(preset_levels)),
                (1, 1, invalid),
                (1, 2, pyramid(2)),
                (1, 3, pyramid(3)),
                (7, 5, pyramid(5)),
                (1, 255, pyramid(255)),
                (1, 256, invalid),
                (1, u32::MAX, invalid),
            ] {
                let cfg = cc_config {
                    multiscale,
                    pyramid_levels,
                    ..base
                };
                let got = convert::to_detector_config(&cfg);
                assert_eq!(
                    got.map(|c| c.multiscale),
                    expected,
                    "multiscale {multiscale}, pyramid_levels {pyramid_levels}"
                );
                if let Ok(rust) = got {
                    let flat = convert::flatten(&rust);
                    assert_eq!(convert::to_detector_config(&flat), Ok(rust));
                }
            }
        }
    }

    /// Every combination of the `refiner` tag and `refiner_radius`.
    #[test]
    fn refiner_radius_applies_with_a_refiner() {
        use chess_corners::{ImageRefiner, SaddlePointConfig};

        let saddle_point = |radius| {
            let mut config = SaddlePointConfig::default();
            config.radius = radius;
            Ok(Some(ImageRefiner::SaddlePoint(config)))
        };
        let invalid = Err(cc_status::CC_ERR_INVALID_CONFIG);
        for base in [cc_config_chess(), cc_config_radon()] {
            for (refiner, refiner_radius, expected) in [
                (CC_IMAGE_REFINER_NONE, 0, Ok(None)),
                (CC_IMAGE_REFINER_NONE, 2, Ok(None)),
                (CC_IMAGE_REFINER_NONE, u32::MAX, Ok(None)),
                (CC_IMAGE_REFINER_SADDLE_POINT, 0, saddle_point(2)),
                (CC_IMAGE_REFINER_SADDLE_POINT, 1, saddle_point(1)),
                (CC_IMAGE_REFINER_SADDLE_POINT, 2, saddle_point(2)),
                (CC_IMAGE_REFINER_SADDLE_POINT, 3, saddle_point(3)),
                (CC_IMAGE_REFINER_SADDLE_POINT, 255, saddle_point(255)),
                (CC_IMAGE_REFINER_SADDLE_POINT, 256, invalid),
                (CC_IMAGE_REFINER_SADDLE_POINT, u32::MAX, invalid),
                (99, 0, invalid),
            ] {
                let cfg = cc_config {
                    refiner,
                    refiner_radius,
                    ..base
                };
                // The conversion plus the check `cc_detect_u8` makes.
                let got = convert::to_detector_config(&cfg)
                    .and_then(|c| c.validate().map(|()| c).map_err(|e| convert::map_error(&e)));
                assert_eq!(
                    got.map(|c| c.refiner),
                    expected,
                    "refiner {refiner}, refiner_radius {refiner_radius}"
                );
                if let Ok(rust) = got {
                    let flat = convert::flatten(&rust);
                    assert_eq!(convert::to_detector_config(&flat), Ok(rust));
                }
            }
        }
    }

    #[test]
    fn out_of_range_tags_are_rejected() {
        let mut cfg = cc_config_chess();
        cfg.strategy = 99;
        assert_eq!(
            convert::to_detector_config(&cfg),
            Err(cc_status::CC_ERR_INVALID_CONFIG)
        );
    }

    #[test]
    fn out_of_range_refiner_is_rejected() {
        let mut cfg = cc_config_chess();
        cfg.refiner = 99;
        assert_eq!(
            convert::to_detector_config(&cfg),
            Err(cc_status::CC_ERR_INVALID_CONFIG)
        );
    }

    #[test]
    fn null_arguments_are_rejected() {
        let mut out = cc_result {
            corners: ptr::null_mut(),
            len: 0,
            has_noise_sigma: 0,
            noise_sigma: 0.0,
        };
        let cfg = cc_config_chess();
        // SAFETY: passing a null pixel pointer is exactly the contract
        // violation the null check guards against.
        let status = unsafe { cc_detect_u8(ptr::null(), 8, 8, &cfg, &mut out) };
        assert_eq!(status, cc_status::CC_ERR_NULL_POINTER);
    }

    #[test]
    fn abi_version_is_stable() {
        assert_eq!(cc_abi_version(), 10);
    }

    #[test]
    fn on_refiner_reject_round_trips_and_rejects_unknown_tags() {
        use chess_corners::{DetectionStrategy, OnRefinerReject};

        let mut cfg = cc_config_chess();
        assert_eq!(cfg.on_refiner_reject, CC_ON_REFINER_REJECT_DROP);
        cfg.refiner = CC_IMAGE_REFINER_SADDLE_POINT;
        cfg.on_refiner_reject = CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS;
        let detector = convert::to_detector_config(&cfg).expect("valid config");
        let DetectionStrategy::Chess(chess) = detector.strategy else {
            panic!("expected the ChESS strategy");
        };
        assert_eq!(chess.on_refiner_reject, OnRefinerReject::KeepCenterOfMass);
        assert_eq!(
            convert::flatten(&detector).on_refiner_reject,
            CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS
        );
        cfg.on_refiner_reject = 7;
        assert_eq!(
            convert::to_detector_config(&cfg).unwrap_err(),
            cc_status::CC_ERR_INVALID_CONFIG
        );
    }

    #[test]
    fn out_of_range_chess_ring_is_rejected() {
        let mut cfg = cc_config_chess();
        cfg.chess_ring = 99;
        assert_eq!(
            convert::to_detector_config(&cfg),
            Err(cc_status::CC_ERR_INVALID_CONFIG)
        );
    }

    #[test]
    fn out_of_range_peak_fit_is_rejected() {
        let mut cfg = cc_config_radon();
        cfg.peak_fit = 99;
        assert_eq!(
            convert::to_detector_config(&cfg),
            Err(cc_status::CC_ERR_INVALID_CONFIG)
        );
    }

    /// Values no detector can run are `CC_ERR_INVALID_CONFIG` from the
    /// detect call; an invalid upscale factor keeps its own status.
    #[test]
    fn invalid_values_are_rejected_by_detect() {
        let detect = |cfg: &cc_config| {
            let pixels = [0u8; 16 * 16];
            let mut out = cc_result {
                corners: ptr::null_mut(),
                len: 0,
                has_noise_sigma: 0,
                noise_sigma: 0.0,
            };
            // SAFETY: `pixels` holds 16 * 16 bytes; `cfg` and `out` are live.
            let status = unsafe { cc_detect_u8(pixels.as_ptr(), 16, 16, cfg, &mut out) };
            // SAFETY: `out` is untouched on error and owned by the library
            // on success; both are valid to free.
            unsafe { cc_result_free(&mut out) };
            status
        };
        type Edit = fn(&mut cc_config);
        let cases: [(cc_config, Edit, cc_status); 8] = [
            (cc_config_chess(), |_| {}, cc_status::CC_OK),
            (
                cc_config_chess(),
                |c| c.merge_radius = 0.0,
                cc_status::CC_OK,
            ),
            (
                cc_config_chess(),
                |c| c.strategy = CC_STRATEGY_RADON,
                cc_status::CC_ERR_INVALID_CONFIG,
            ),
            (
                cc_config_chess(),
                |c| c.threshold = f32::NAN,
                cc_status::CC_ERR_INVALID_CONFIG,
            ),
            (
                cc_config_radon(),
                |c| c.threshold = 1.5,
                cc_status::CC_ERR_INVALID_CONFIG,
            ),
            (
                cc_config_chess(),
                |c| c.merge_radius = -1.0,
                cc_status::CC_ERR_INVALID_CONFIG,
            ),
            (
                cc_config_chess(),
                |c| c.nms_radius = 0,
                cc_status::CC_ERR_INVALID_CONFIG,
            ),
            (
                cc_config_chess(),
                |c| c.upscale_factor = 9,
                cc_status::CC_ERR_UPSCALE,
            ),
        ];
        for (i, (mut cfg, edit, expected)) in cases.into_iter().enumerate() {
            edit(&mut cfg);
            assert_eq!(detect(&cfg), expected, "case {i}");
        }
        // A zero-initialised config is usable.
        assert_eq!(detect(&convert::zeroed_config()), cc_status::CC_OK);
    }

    #[test]
    fn invalid_upscale_factor_is_rejected() {
        // 0 is the explicit off-state (valid); 1 and 5 are invalid factors.
        for bad in [1u32, 5, 8] {
            let mut cfg = cc_config_chess();
            cfg.upscale_factor = bad;
            assert_eq!(
                convert::to_detector_config(&cfg),
                Err(cc_status::CC_ERR_UPSCALE),
                "factor {bad} should be rejected"
            );
        }
    }

    /// A noisy 8 px-cell board, `BOARD × BOARD` pixels.
    const BOARD: u32 = 96;

    fn board() -> Vec<u8> {
        let size = BOARD;
        let mut img = vec![0u8; (size * size) as usize];
        let mut state = 7u32;
        for y in 0..size {
            for x in 0..size {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = (state >> 16) % 7;
                let bright = ((x / 8) + (y / 8)) % 2 == 0;
                img[(y * size + x) as usize] = if bright { 197 } else { 37 } + noise as u8;
            }
        }
        img
    }

    /// Detect on [`board`] through the C entry point and return the corners
    /// (freed before returning).
    fn detect_board(cfg: &cc_config) -> Result<Vec<cc_corner>, cc_status> {
        detect_board_frame(cfg).map(|(corners, _)| corners)
    }

    /// [`detect_board`] with the result's noise σ (`None` when unset).
    fn detect_board_frame(cfg: &cc_config) -> Result<(Vec<cc_corner>, Option<f32>), cc_status> {
        let (img, size) = (board(), BOARD);
        let mut out = cc_result {
            corners: ptr::null_mut(),
            len: 0,
            has_noise_sigma: 0,
            noise_sigma: 0.0,
        };
        // SAFETY: `img` holds `size * size` bytes; `cfg` and `out` are valid.
        let status = unsafe { cc_detect_u8(img.as_ptr(), size, size, cfg, &mut out) };
        if status != cc_status::CC_OK {
            return Err(status);
        }
        // SAFETY: on success `out` describes `len` initialised corners.
        let corners = unsafe { slice::from_raw_parts(out.corners, out.len) }.to_vec();
        let sigma = (out.has_noise_sigma == 1).then_some(out.noise_sigma);
        // SAFETY: `out` came from `cc_detect_u8` and is freed exactly once.
        unsafe { cc_result_free(&mut out) };
        assert_eq!((out.has_noise_sigma, out.noise_sigma), (0, 0.0));
        Ok((corners, sigma))
    }

    #[test]
    fn result_reports_the_noise_sigma() {
        let img = board();
        let (mut estimate, mut has) = (0.0f32, 0u32);
        // SAFETY: `img` holds `BOARD * BOARD` bytes; both outputs are writable.
        let status = unsafe {
            cc_estimate_noise_sigma_u8(img.as_ptr(), BOARD, BOARD, &mut estimate, &mut has)
        };
        assert_eq!((status, has), (cc_status::CC_OK, 1));
        for base in [cc_config_chess(), cc_config_radon()] {
            let mut cfg = base;
            cfg.uncertainty = CC_UNCERTAINTY_PROPAGATED;
            let (_, sigma) = detect_board_frame(&cfg).expect("detection");
            assert_eq!(sigma, Some(estimate), "estimated per image");
            cfg.has_noise_sigma = 1;
            cfg.noise_sigma = 1.25;
            let (_, sigma) = detect_board_frame(&cfg).expect("detection");
            assert_eq!(sigma, Some(1.25), "supplied");
            // The noise level is not read under `CC_UNCERTAINTY_OFF`, not
            // even to validate it.
            cfg.uncertainty = CC_UNCERTAINTY_OFF;
            cfg.noise_sigma = -1.0;
            let (corners, sigma) = detect_board_frame(&cfg).expect("detection");
            assert!(!corners.is_empty());
            assert_eq!(sigma, None, "no covariance, no noise level");
        }
    }

    #[test]
    fn saddle_point_corners_carry_a_covariance() {
        let mut cfg = cc_config_chess();
        cfg.uncertainty = CC_UNCERTAINTY_PROPAGATED;
        cfg.refiner = CC_IMAGE_REFINER_SADDLE_POINT;
        let corners = detect_board(&cfg).expect("detection");
        assert!(!corners.is_empty());
        assert!(corners.iter().any(|c| c.has_position_covariance == 1));
        for c in corners.iter().filter(|c| c.has_position_covariance == 1) {
            let p = c.position_covariance;
            assert!(p.xx > 0.0 && p.yy > 0.0 && p.xx * p.yy > p.xy * p.xy);
        }
        // The center of mass (no image refiner) reports one too.
        cfg.refiner = cc_config_chess().refiner;
        assert_eq!(cfg.refiner, CC_IMAGE_REFINER_NONE);
        let plain = detect_board(&cfg).expect("detection");
        assert!(plain.iter().any(|c| c.has_position_covariance == 1));
    }

    #[test]
    fn uncertainty_off_drops_covariance_not_positions() {
        for mut base in [cc_config_chess(), cc_config_radon()] {
            base.uncertainty = CC_UNCERTAINTY_PROPAGATED;
            let on = detect_board(&base).expect("detection");
            assert!(on.iter().any(|c| c.has_position_covariance == 1));
            let mut cfg = base;
            cfg.uncertainty = CC_UNCERTAINTY_OFF;
            let off = detect_board(&cfg).expect("detection");
            assert!(!off.is_empty());
            assert!(off.iter().all(|c| c.has_position_covariance == 0));
            assert_eq!(on.len(), off.len());
            for (a, b) in on.iter().zip(off.iter()) {
                assert_eq!((a.x, a.y), (b.x, b.y));
            }
        }
    }

    #[test]
    fn uncertainty_tag_is_validated_and_defaults_to_off() {
        for cfg in [
            cc_config_default(),
            cc_config_fast(),
            cc_config_balanced(),
            cc_config_thorough(),
            cc_config_chess(),
            cc_config_chess_multiscale(),
            cc_config_radon(),
            cc_config_radon_multiscale(),
        ] {
            assert_eq!(cfg.uncertainty, CC_UNCERTAINTY_OFF);
        }
        let corners = detect_board(&cc_config_default()).expect("detection");
        assert!(!corners.is_empty());
        assert!(corners.iter().all(|c| c.has_position_covariance == 0));
        let mut cfg = cc_config_chess();
        let rs = convert::to_detector_config(&cfg).expect("valid");
        assert_eq!(rs.uncertainty, chess_corners::Uncertainty::Off);
        // Tag 0, the value of a zero-initialised config, is `Off`.
        assert_eq!(CC_UNCERTAINTY_OFF, 0);
        // `Propagated` carries its noise level both ways.
        use chess_corners::{NoiseLevel, Uncertainty};
        cfg.uncertainty = CC_UNCERTAINTY_PROPAGATED;
        for (has, sigma, noise) in [
            (0, 0.0, NoiseLevel::Estimate),
            (1, 1.5, NoiseLevel::Known(1.5)),
        ] {
            cfg.has_noise_sigma = has;
            cfg.noise_sigma = sigma;
            let rs = convert::to_detector_config(&cfg).expect("valid");
            assert_eq!(rs.uncertainty, Uncertainty::Propagated { noise });
            let flat = convert::flatten(&rs);
            assert_eq!(
                (flat.uncertainty, flat.has_noise_sigma, flat.noise_sigma),
                (CC_UNCERTAINTY_PROPAGATED, has, sigma)
            );
        }
        cfg.uncertainty = 99;
        assert_eq!(
            convert::to_detector_config(&cfg),
            Err(cc_status::CC_ERR_INVALID_CONFIG)
        );
    }

    #[test]
    fn noise_sigma_is_read_only_under_propagated() {
        let mut cfg = cc_config_chess();
        assert_eq!(cfg.has_noise_sigma, 0);
        cfg.has_noise_sigma = 1;
        cfg.noise_sigma = -1.0;
        // Off: not read, so neither validated nor carried.
        let rs = convert::to_detector_config(&cfg).expect("valid");
        assert_eq!(rs.uncertainty, chess_corners::Uncertainty::Off);
        let back = convert::flatten(&rs);
        assert_eq!((back.has_noise_sigma, back.noise_sigma), (0, 0.0));
        assert!(detect_board(&cfg).is_ok());
        // Propagated: validated when the detector is built.
        cfg.uncertainty = CC_UNCERTAINTY_PROPAGATED;
        assert_eq!(
            detect_board(&cfg).map(|c| c.len()),
            Err(cc_status::CC_ERR_INVALID_CONFIG)
        );
    }

    #[test]
    fn image_refiner_tags_round_trip_for_both_strategies() {
        for mut cfg in [cc_config_chess(), cc_config_radon()] {
            cfg.refiner = CC_IMAGE_REFINER_NONE;
            let rs = convert::to_detector_config(&cfg).expect("valid");
            assert_eq!(rs.refiner, None);
            cfg.refiner = CC_IMAGE_REFINER_SADDLE_POINT;
            let rs = convert::to_detector_config(&cfg).expect("valid");
            assert_eq!(
                rs.refiner,
                Some(chess_corners::ImageRefiner::saddle_point())
            );
            assert_eq!(convert::flatten(&rs).refiner, CC_IMAGE_REFINER_SADDLE_POINT);
            cfg.refiner = 2;
            assert_eq!(
                convert::to_detector_config(&cfg),
                Err(cc_status::CC_ERR_INVALID_CONFIG)
            );
        }
    }

    #[test]
    fn radon_saddle_point_corners_carry_a_covariance() {
        let mut cfg = cc_config_radon();
        cfg.uncertainty = CC_UNCERTAINTY_PROPAGATED;
        cfg.has_noise_sigma = 1;
        cfg.noise_sigma = 2.0;
        assert_eq!(cfg.refiner, CC_IMAGE_REFINER_SADDLE_POINT);
        let corners = detect_board(&cfg).expect("detection");
        assert!(corners.iter().any(|c| c.has_position_covariance == 1));
        cfg.refiner = CC_IMAGE_REFINER_NONE;
        let plain = detect_board(&cfg).expect("detection");
        assert!(!plain.is_empty());
        assert!(plain.iter().any(|c| c.has_position_covariance == 1));
    }

    #[test]
    fn noise_estimate_matches_the_facade() {
        let size = 96u32;
        let mut img = vec![0u8; (size * size) as usize];
        let mut state = 3u32;
        for y in 0..size {
            for x in 0..size {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let bright = ((x / 8) + (y / 8)) % 2 == 0;
                img[(y * size + x) as usize] =
                    if bright { 190 } else { 50 } + ((state >> 16) % 9) as u8;
            }
        }
        let (mut sigma, mut has) = (-1.0f32, 7u32);
        // SAFETY: `img` holds `size * size` bytes; the outputs are writable.
        let st =
            unsafe { cc_estimate_noise_sigma_u8(img.as_ptr(), size, size, &mut sigma, &mut has) };
        assert_eq!(st, cc_status::CC_OK);
        let expected = chess_corners::estimate_noise_sigma_u8(&img, size, size).unwrap();
        assert_eq!((has == 1).then_some(sigma), expected);
        assert!(expected.is_some());

        // SAFETY: a null pixel pointer is the violation the check guards.
        let st =
            unsafe { cc_estimate_noise_sigma_u8(ptr::null(), size, size, &mut sigma, &mut has) };
        assert_eq!(st, cc_status::CC_ERR_NULL_POINTER);
        // SAFETY: as above; zero dimensions are rejected before any read.
        let st = unsafe { cc_estimate_noise_sigma_u8(img.as_ptr(), 0, size, &mut sigma, &mut has) };
        assert_eq!(st, cc_status::CC_ERR_DIMENSION_MISMATCH);
    }

    #[test]
    fn zero_upscale_factor_is_disabled() {
        let mut cfg = cc_config_chess();
        cfg.upscale_factor = 0;
        assert!(convert::to_detector_config(&cfg).is_ok());
    }

    fn empty_result() -> cc_result {
        cc_result {
            corners: ptr::null_mut(),
            len: 0,
            has_noise_sigma: 0,
            noise_sigma: 0.0,
        }
    }

    /// The corners of `out`, which is freed.
    fn take(out: &mut cc_result) -> Vec<[u32; 3]> {
        // SAFETY: `out` describes `len` initialised corners.
        let corners = unsafe { slice::from_raw_parts(out.corners, out.len) };
        let bits = corners
            .iter()
            .map(|c| [c.x, c.y, c.response].map(f32::to_bits))
            .collect();
        // SAFETY: freed once.
        unsafe { cc_result_free(out) };
        bits
    }

    /// A handle returns what the one-shot call returns, for images that grow
    /// and shrink, with or without padding, and in an ROI of the whole image.
    #[test]
    fn handle_matches_the_one_shot_call() {
        let board = board();
        for cfg in [
            cc_config_fast(),
            cc_config_thorough(),
            cc_config_radon_multiscale(),
        ] {
            let mut handle = ptr::null_mut();
            // SAFETY: both pointers are valid.
            assert_eq!(
                unsafe { cc_detector_create(&cfg, &mut handle) },
                cc_status::CC_OK
            );
            for (w, h) in [(96u32, 96u32), (40, 90), (96, 50), (4, 4), (96, 96)] {
                let stride = BOARD as usize;
                let tight: Vec<u8> = board
                    .chunks(stride)
                    .take(h as usize)
                    .flat_map(|row| &row[..w as usize])
                    .copied()
                    .collect();
                // The last row ends at its last pixel, without padding.
                let padded = &board[..stride * (h as usize - 1) + w as usize];
                let mut out = empty_result();
                // SAFETY: `tight` holds `w * h` bytes, `padded` `h` rows of
                // `w` bytes that are `stride` apart; the rest is live.
                let expected = unsafe {
                    let st = cc_detect_u8(tight.as_ptr(), w, h, &cfg, &mut out);
                    assert_eq!(st, cc_status::CC_OK);
                    take(&mut out)
                };
                let big = u32::MAX;
                for (pixels, stride) in [(&tight[..], 0), (&tight, w as usize), (padded, stride)] {
                    // SAFETY: as above.
                    unsafe {
                        let p = pixels.as_ptr();
                        let st = cc_detector_detect_u8(handle, p, w, h, stride, &mut out);
                        assert_eq!(st, cc_status::CC_OK);
                        assert_eq!(take(&mut out), expected, "{w}x{h}, stride {stride}");
                        let st = cc_detector_detect_u8_roi(
                            handle, p, w, h, stride, 0, 0, big, big, &mut out,
                        );
                        assert_eq!(st, cc_status::CC_OK);
                        assert_eq!(take(&mut out), expected, "{w}x{h}, stride {stride}, ROI");
                    }
                }
            }
            // SAFETY: destroyed once.
            unsafe { cc_detector_destroy(handle) };
        }
    }

    #[test]
    fn handle_rejects_invalid_arguments() {
        let mut cfg = cc_config_default();
        let mut handle = ptr::null_mut();
        let mut out = empty_result();
        let image = board();
        let pixels = image.as_ptr();
        // SAFETY: null pointers are what the checks guard against; the others
        // are valid, and an invalid size is rejected before any read.
        unsafe {
            let null = cc_status::CC_ERR_NULL_POINTER;
            assert_eq!(cc_detector_create(ptr::null(), &mut handle), null);
            assert_eq!(cc_detector_create(&cfg, ptr::null_mut()), null);
            cfg.upscale_factor = 9;
            let st = cc_detector_create(&cfg, &mut handle);
            assert_eq!(st, cc_status::CC_ERR_UPSCALE);
            assert!(handle.is_null(), "untouched on error");

            let cfg = cc_config_default();
            assert_eq!(cc_detector_create(&cfg, &mut handle), cc_status::CC_OK);
            let mut detect =
                |d, p, w, h, stride| cc_detector_detect_u8(d, p, w, h, stride, &mut out);
            assert_eq!(detect(ptr::null_mut(), pixels, 8, 8, 0), null);
            assert_eq!(detect(handle, ptr::null(), 8, 8, 0), null);
            for (w, h, stride) in [
                (0, 8, 0),
                (8, 0, 0),
                (0, 8, 8),
                (8, 8, 7),
                (8, 8, usize::MAX),
                (8, 3, usize::MAX / 4),
            ] {
                let st = detect(handle, pixels, w, h, stride);
                assert_eq!(
                    st,
                    cc_status::CC_ERR_DIMENSION_MISMATCH,
                    "{w}x{h}, {stride}"
                );
            }
            let st = cc_detector_detect_u8(handle, pixels, 8, 8, 0, ptr::null_mut());
            assert_eq!(st, null);
            for [x0, y0, x1, y1] in [[5, 0, 5, 8], [0, 8, 8, 2]] {
                let st =
                    cc_detector_detect_u8_roi(handle, pixels, 8, 8, 0, x0, y0, x1, y1, &mut out);
                assert_eq!(st, cc_status::CC_ERR_INVALID_ROI);
            }
            assert!(out.corners.is_null(), "untouched on error");
            // The handle still works.
            let st = cc_detector_detect_u8(handle, pixels, BOARD, BOARD, 0, &mut out);
            assert_eq!(st, cc_status::CC_OK);
            assert!(!take(&mut out).is_empty());
            cc_detector_destroy(handle);
            cc_detector_destroy(ptr::null_mut());
        }
    }
}
