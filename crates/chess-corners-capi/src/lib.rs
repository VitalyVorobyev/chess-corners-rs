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

use chess_corners::{Detector, DetectorConfig, Roi};

// ─── Enum-tag typedefs ──────────────────────────────────────────────────
//
// These tags are written by C, so they are plain `u32` typedefs with named
// constants rather than Rust enums: loading an out-of-range Rust enum
// discriminant from C-filled memory would be undefined behaviour. The
// conversion layer validates each tag and rejects unknown values.

/// Resolution at which corners are searched, relative to the image, stored in
/// `cc_config::scale`. A higher one finds smaller squares and costs time in
/// proportion to its pixels. No tag is zero.
pub type cc_search_scale_t = u32;
/// Search a half-resolution copy, then the full resolution in a small window
/// around each corner found there. An image whose shorter side is below 256 px
/// is searched as by `CC_SCALE_FULL`.
pub const CC_SCALE_HALF: cc_search_scale_t = 1;
/// Search the image as it is.
pub const CC_SCALE_FULL: cc_search_scale_t = 2;
/// Search a copy enlarged 2 times.
pub const CC_SCALE_DOUBLE: cc_search_scale_t = 3;
/// Search a copy enlarged 3 times.
pub const CC_SCALE_TRIPLE: cc_search_scale_t = 4;
/// Search a copy enlarged 4 times.
pub const CC_SCALE_QUADRUPLE: cc_search_scale_t = 5;

/// What places each corner on the image, stored in `cc_config::refiner`.
pub type cc_image_refiner_t = u32;
/// Nothing: a corner stays at the center of mass of the detector's response.
pub const CC_IMAGE_REFINER_NONE: cc_image_refiner_t = 0;
/// The saddle point of a quadratic surface fitted to the pixels around the
/// corner.
pub const CC_IMAGE_REFINER_SADDLE_POINT: cc_image_refiner_t = 1;

/// What happens to a corner the image refiner rejects or does not converge on,
/// stored in `cc_config::on_reject`.
pub type cc_on_reject_t = u32;
/// Drop a rejected corner, and keep a non-converged one at its first fit.
pub const CC_ON_REJECT_DROP: cc_on_reject_t = 0;
/// Give both kinds of corner their center-of-mass position. The refiner then
/// filters no noise: on a noisy image raise the threshold.
pub const CC_ON_REJECT_KEEP_CENTER_OF_MASS: cc_on_reject_t = 1;

/// How the directions of the two grid axes are fitted at each corner, stored in
/// `cc_config::orientation`.
pub type cc_orientation_method_t = u32;
/// Fit a model of the corner to the 16 samples of the detector's ring.
pub const CC_ORIENTATION_RING_FIT: cc_orientation_method_t = 0;
/// Fit every pixel within 5.5 or 8 px: more accurate than the ring fit on
/// overexposed or skewed corners, at several times the cost.
pub const CC_ORIENTATION_DISK_FIT: cc_orientation_method_t = 1;
/// Skip the fit, the largest cost per corner. Corners then have
/// `cc_corner::has_orientation == 0` and a zeroed `axes` array.
pub const CC_ORIENTATION_NONE: cc_orientation_method_t = 2;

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
    /// the deterministic bias of the fit is not in it.
    pub fit_std_error: f32,
}

/// One detected chessboard corner in full-resolution image pixels.
///
/// The two axes follow the joint polarity convention of the Rust
/// `CornerDescriptor`: `axes[0].angle` lies in `[0, π)` and `axes[1].angle`
/// in `(axes[0].angle, axes[0].angle + π)`. Turning from one to the other,
/// clockwise on the screen, crosses a dark sector of the corner.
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
    /// `1` when `axes` holds a fitted orientation, `0` when the
    /// orientation fit was skipped (`CC_ORIENTATION_NONE`) and `axes`
    /// is zeroed.
    pub has_orientation: u8,
}

/// Owned array of detected corners returned by a detect function.
///
/// The library allocates `corners`; release it with `cc_result_free`.
#[repr(C)]
#[derive(Debug)]
pub struct cc_result {
    /// Pointer to `len` corners. May be null when `len == 0`.
    pub corners: *mut cc_corner,
    /// Number of corners pointed to by `corners`.
    pub len: usize,
}

// ─── Flat configuration (C writes) ──────────────────────────────────────

/// Detector configuration.
///
/// Start from a preset (`cc_config_default`, `cc_config_fast`, …) and change the
/// fields your images need. An unknown tag in any field is
/// `CC_ERR_INVALID_CONFIG`, and so is a zero-initialised `cc_config`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct cc_config {
    /// A corner needs a response above it, finite and `>= 0`. Lower it to get
    /// fainter corners, raise it to get fewer false ones.
    pub threshold: f32,
    /// One of the `CC_SCALE_*` constants.
    pub scale: cc_search_scale_t,
    /// One of the `CC_IMAGE_REFINER_*` constants.
    pub refiner: cc_image_refiner_t,
    /// Half-size of the saddle-point refiner's patch in image pixels, `1` to
    /// `255`; ignored without a refiner. The patch must hold the corner and
    /// nothing else: `3` suits plain boards, `2` small squares, and `1` sharp
    /// ChArUco boards with squares below about 18 px.
    pub refiner_radius: u32,
    /// One of the `CC_ON_REJECT_*` constants; no effect without a refiner.
    pub on_reject: cc_on_reject_t,
    /// One of the `CC_ORIENTATION_*` constants.
    pub orientation: cc_orientation_method_t,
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
    /// The image dimensions were invalid (zero, a row stride smaller than the
    /// width, or so large that the platform cannot address the memory for a
    /// search at `cc_config::scale`).
    CC_ERR_DIMENSION_MISMATCH,
    /// The configuration was invalid: an unknown tag, or a `threshold` or
    /// `refiner_radius` out of range.
    CC_ERR_INVALID_CONFIG,
    /// A panic was trapped at the FFI boundary.
    CC_ERR_PANIC,
    /// The region of interest was empty (`x0 >= x1` or `y0 >= y1`).
    CC_ERR_INVALID_ROI,
}

// ─── Configuration presets ──────────────────────────────────────────────

/// Default configuration: `cc_config_balanced()`.
#[no_mangle]
pub extern "C" fn cc_config_default() -> cc_config {
    config_preset(DetectorConfig::default)
}

/// Search at half resolution: the fastest level on large images, for
/// chessboard squares of 14 px and more, ChArUco squares of 80 px and more. See
/// <https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need>
#[no_mangle]
pub extern "C" fn cc_config_fast() -> cc_config {
    config_preset(DetectorConfig::fast)
}

/// Search at full resolution: the default level, for chessboard squares of 7 px
/// and more, PuzzleBoard squares of 20 px and more, ChArUco squares of 40 px
/// and more.
#[no_mangle]
pub extern "C" fn cc_config_balanced() -> cc_config {
    config_preset(DetectorConfig::balanced)
}

/// Search at double resolution: the slowest level, for chessboard squares of
/// 5 px and more, ChArUco squares of 20 px and more. It finds smaller squares;
/// its positions are better only beside markers and dots, and on small squares.
#[no_mangle]
pub extern "C" fn cc_config_thorough() -> cc_config {
    config_preset(DetectorConfig::thorough)
}

/// Flatten a preset, trapping the panic for a value without a C encoding. The
/// config is then all zeros, which every detect function rejects.
fn config_preset(make: fn() -> DetectorConfig) -> cc_config {
    catch_unwind(AssertUnwindSafe(|| convert::flatten(&make()))).unwrap_or(convert::INVALID_CONFIG)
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
/// image gives, in full-image coordinates. The part of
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
/// `r->len` is zero.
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
        cc_status::CC_ERR_INVALID_CONFIG => b"invalid configuration\0",
        cc_status::CC_ERR_PANIC => b"internal panic trapped at the FFI boundary\0",
        cc_status::CC_ERR_INVALID_ROI => b"empty region of interest\0",
    };
    bytes.as_ptr().cast()
}

/// ABI version of this library. Bumped manually on any breaking ABI change.
#[no_mangle]
pub extern "C" fn cc_abi_version() -> u32 {
    11
}

#[cfg(test)]
mod tests {
    use super::*;

    const INVALID: cc_status = cc_status::CC_ERR_INVALID_CONFIG;

    /// The facade config of `cfg`, or the status a detect function returns.
    fn lower(cfg: &cc_config) -> Result<DetectorConfig, cc_status> {
        let config = convert::to_detector_config(cfg)?;
        match config.validate() {
            Ok(()) => Ok(config),
            Err(e) => Err(convert::map_error(&e)),
        }
    }

    /// Every C preset, the default included, is the Rust config of its name.
    #[test]
    fn presets_are_the_rust_presets() {
        for (name, flat, rust) in [
            ("default", cc_config_default(), DetectorConfig::default()),
            ("fast", cc_config_fast(), DetectorConfig::fast()),
            ("balanced", cc_config_balanced(), DetectorConfig::balanced()),
            ("thorough", cc_config_thorough(), DetectorConfig::thorough()),
        ] {
            assert_eq!(lower(&flat), Ok(rust), "{name}");
        }
    }

    /// Every tag has one Rust value and comes back from it; the next tag, and
    /// for the scale also zero, is an error.
    #[test]
    fn tags_map_to_the_rust_values() {
        use chess_corners::{OnReject, OrientationMethod, SaddlePoint, SearchScale};

        let base = DetectorConfig::balanced();
        let saddle = |on_reject| base.with_refiner(SaddlePoint::new(3).with_on_reject(on_reject));
        type Field = fn(&mut cc_config) -> &mut u32;
        let scale: Field = |c| &mut c.scale;
        let refiner: Field = |c| &mut c.refiner;
        let on_reject: Field = |c| &mut c.on_reject;
        let orientation: Field = |c| &mut c.orientation;
        for (field, tag, expected) in [
            (scale, 0, Err(INVALID)),
            (scale, CC_SCALE_HALF, Ok(base.with_scale(SearchScale::Half))),
            (scale, CC_SCALE_FULL, Ok(base)),
            (
                scale,
                CC_SCALE_DOUBLE,
                Ok(base.with_scale(SearchScale::Double)),
            ),
            (
                scale,
                CC_SCALE_TRIPLE,
                Ok(base.with_scale(SearchScale::Triple)),
            ),
            (
                scale,
                CC_SCALE_QUADRUPLE,
                Ok(base.with_scale(SearchScale::Quadruple)),
            ),
            (scale, 6, Err(INVALID)),
            (refiner, CC_IMAGE_REFINER_NONE, Ok(base.without_refiner())),
            (refiner, CC_IMAGE_REFINER_SADDLE_POINT, Ok(base)),
            (refiner, 2, Err(INVALID)),
            (on_reject, CC_ON_REJECT_DROP, Ok(saddle(OnReject::Drop))),
            (
                on_reject,
                CC_ON_REJECT_KEEP_CENTER_OF_MASS,
                Ok(saddle(OnReject::KeepCenterOfMass)),
            ),
            (on_reject, 2, Err(INVALID)),
            (orientation, CC_ORIENTATION_RING_FIT, Ok(base)),
            (
                orientation,
                CC_ORIENTATION_DISK_FIT,
                Ok(base.with_orientation(OrientationMethod::DiskFit)),
            ),
            (
                orientation,
                CC_ORIENTATION_NONE,
                Ok(base.without_orientation()),
            ),
            (orientation, 3, Err(INVALID)),
        ] {
            let mut cfg = cc_config_balanced();
            *field(&mut cfg) = tag;
            assert_eq!(lower(&cfg), expected, "{cfg:?}");
            if let Ok(rust) = expected {
                assert_eq!(*field(&mut convert::flatten(&rust)), tag, "{cfg:?}");
            }
        }
    }

    /// Numbers no detector can run are an error; the radius of a refiner that
    /// is off is not looked at.
    #[test]
    fn numbers_out_of_range_are_rejected() {
        for (threshold, refiner_radius, ok) in [
            (0.0, 1, true),
            (30.0, 255, true),
            (-1.0, 3, false),
            (f32::NAN, 3, false),
            (30.0, 0, false),
            (30.0, 256, false),
            (30.0, u32::MAX, false),
        ] {
            let mut cfg = cc_config {
                threshold,
                refiner_radius,
                ..cc_config_default()
            };
            assert_eq!(lower(&cfg).is_ok(), ok, "{cfg:?}");
            cfg.refiner = CC_IMAGE_REFINER_NONE;
            assert_eq!(lower(&cfg).is_ok(), threshold >= 0.0, "{cfg:?}");
        }
    }

    #[test]
    fn zeroed_config_is_rejected() {
        assert_eq!(lower(&convert::INVALID_CONFIG), Err(INVALID));
    }

    #[test]
    fn null_arguments_are_rejected() {
        let mut out = empty_result();
        let cfg = cc_config_default();
        // SAFETY: passing a null pixel pointer is exactly the contract
        // violation the null check guards against.
        let status = unsafe { cc_detect_u8(ptr::null(), 8, 8, &cfg, &mut out) };
        assert_eq!(status, cc_status::CC_ERR_NULL_POINTER);
    }

    #[test]
    fn abi_version_is_stable() {
        assert_eq!(cc_abi_version(), 11);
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

    fn empty_result() -> cc_result {
        cc_result {
            corners: ptr::null_mut(),
            len: 0,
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
        for cfg in [cc_config_fast(), cc_config_thorough()] {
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
            cfg.scale = 9;
            assert_eq!(cc_detector_create(&cfg, &mut handle), INVALID);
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
