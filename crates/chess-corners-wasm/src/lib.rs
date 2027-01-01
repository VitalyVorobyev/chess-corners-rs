//! WebAssembly bindings for the ChESS corner detector.
//!
//! Construct a typed [`DetectorConfig`] (with nested [`DetectionStrategy`],
//! [`ChessConfig`], [`ImageRefiner`],
//! [`MultiscaleConfig`], [`UpscaleConfig`]), then pass it to
//! [`ChessDetector::with_config`]. The typed config tree is the single
//! source of truth for every detector knob.
//!
//! # Editing nested typed configs
//!
//! Nested edits propagate naturally — getters hand back a wrapper
//! backed by the same shared cell as the parent, so chained mutation
//! works without a round-trip:
//!
//! ```ignore
//! cfg.strategy.chess.onRefinerReject = OnRefinerReject.KeepCenterOfMass; // propagates
//! cfg.multiscale = MultiscaleConfig.singleScale();                       // propagates
//! ```
//!
//! The optional image refiner is a value set with a builder:
//!
//! ```ignore
//! const refined = cfg.withRefiner(ImageRefiner.saddlePoint());
//! const plain = refined.withoutRefiner();
//! ```
//!
//! See [`config`] for the cell-sharing details.
//!
//! # Enum forward-compatibility
//!
//! When this binding receives a core enum value it does not yet recognise
//! (possible because core enums are `#[non_exhaustive]` and may gain new
//! variants in future releases), it maps the unknown value to the documented
//! default for that enum — for example, an unknown `OrientationMethod` maps
//! to `RingFit`.  This keeps existing JS consumers running against a newer
//! core without breakage until the binding is updated to name the new variant.
//! The config surface itself is built from typed getters/setters and factory
//! constructors rather than a free-form options object, so only declared
//! properties affect the configuration.

// The bindings offer the deprecated settings until 3.0.
#![allow(deprecated)]

pub mod config;
mod diagnostics;

use chess_corners::{Detector as RsDetector, DetectorConfig as RsDetectorConfig, Roi};
use wasm_bindgen::prelude::*;

pub use crate::config::{
    CenterOfMassConfig, ChessConfig, ChessRing, DetectionParams, DetectionStrategy, DetectorConfig,
    ImageRefiner, MultiscaleConfig, OnRefinerReject, OrientationMethod, SaddlePointConfig,
    UpscaleConfig,
};
pub use crate::diagnostics::{DetectionReport, SearchReport, SearchedResponse};

/// Default detector configuration as a JSON string, in the same shape as
/// `schemas/detector_config.json` (the serde shape of
/// `chess_corners::DetectorConfig`). Equivalent to
/// `new DetectorConfig().toJson()`. Feed the result, edited, to
/// `DetectorConfig.fromJson`.
#[wasm_bindgen]
pub fn default_detector_config_json() -> Result<String, JsError> {
    crate::config::config_to_json(&RsDetectorConfig::default())
}

/// Camel-case alias for [`default_detector_config_json`].
#[wasm_bindgen(js_name = defaultDetectorConfigJson)]
pub fn default_detector_config_json_alias() -> Result<String, JsError> {
    default_detector_config_json()
}

/// Convert RGBA pixels to grayscale using BT.601 luminance weights. An
/// error message when `rgba` does not hold `4 * width * height` bytes.
fn rgba_to_gray(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    // `4 * width * height` can exceed `u32`, wasm's `usize`, and even `u64`.
    let expected = 4 * u128::from(width) * u128::from(height);
    if rgba.len() as u128 != expected {
        return Err(format!(
            "RGBA buffer holds {} bytes, expected 4 * width * height = {expected}",
            rgba.len()
        ));
    }
    let gray = rgba.as_chunks::<4>().0.iter().map(|&[r, g, b, _]| {
        let [r, g, b] = [r, g, b].map(f32::from);
        (0.299 * r + 0.587 * g + 0.114 * b) as u8
    });
    Ok(gray.collect())
}

/// The ROI `[x0, y0, x1, y1]`, or an error message when it is empty or
/// starts at a negative position.
fn roi(bounds: [i32; 4]) -> Result<Roi, String> {
    // A negative end is an empty ROI, so clamping it to 0 keeps the error.
    let [x0, y0, x1, y1] = bounds.map(|v| v.max(0) as usize);
    Roi::new(x0, y0, x1, y1)
        .filter(|_| bounds[0] >= 0 && bounds[1] >= 0)
        .ok_or_else(|| format!("ROI must satisfy 0 <= x0 < x1 and 0 <= y0 < y1, got {bounds:?}"))
}

/// Stateful corner detector for use from JavaScript.
///
/// Holds configuration and reusable pyramid buffers so that repeated
/// calls (e.g. from a webcam feed) avoid re-allocating intermediate
/// storage.
#[non_exhaustive]
#[wasm_bindgen]
pub struct ChessDetector {
    inner: RsDetector,
}

impl Default for ChessDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl ChessDetector {
    /// Create a detector with the default configuration,
    /// `DetectorConfig.balanced()`.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: RsDetector::with_default(),
        }
    }

    /// Create a detector seeded from a typed [`DetectorConfig`]. Every
    /// public Rust facade field is reachable through the typed tree;
    /// see the module docs for the cell-sharing semantics. Throws a JS
    /// error string if the config is invalid.
    #[wasm_bindgen(js_name = withConfig)]
    pub fn with_config(config: &DetectorConfig) -> Result<ChessDetector, JsValue> {
        let snapshot = config.snapshot();
        let inner = RsDetector::new(snapshot).map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self { inner })
    }

    /// Snapshot the current configuration as a typed [`DetectorConfig`].
    /// The returned object is a snapshot — its cells are *not* shared
    /// with the detector's live state. Use [`Self::apply_config`] to
    /// commit edits made on the snapshot.
    #[wasm_bindgen(js_name = getConfig)]
    pub fn get_config(&self) -> DetectorConfig {
        DetectorConfig::from_inner_for_js(*self.inner.config())
    }

    /// Replace the detector's configuration with the given typed
    /// [`DetectorConfig`]. Resizes pyramid scratch buffers if the
    /// multiscale settings changed.
    /// Throws a JS error string if the config is
    /// invalid; the detector then keeps its current one.
    #[wasm_bindgen(js_name = applyConfig)]
    pub fn apply_config(&mut self, config: &DetectorConfig) -> Result<(), JsValue> {
        let snapshot = config.snapshot();
        self.inner
            .set_config(snapshot)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    // ---- Detection ----

    /// Detect corners from grayscale u8 pixels.
    ///
    /// Returns a `Float32Array` with stride 7 per corner:
    /// `[x, y, response,
    ///   axis0_angle, axis0_fitStdError, axis1_angle, axis1_fitStdError, ...]`.
    /// Each `*_fitStdError` is the residual-based least-squares standard
    /// error of the axis fit in radians: a fit-quality score (larger means a
    /// less reliable axis), not a calibrated error bound.
    ///
    /// Throws a JS error string if the pixel buffer length does not match
    /// `width * height`.
    pub fn detect(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        self.detect_in(pixels, width, height, None)
    }

    /// Detect corners inside a rectangle of the image only.
    ///
    /// Returns, like `detect` and in full-image coordinates, the corners with
    /// `x0 <= x < x1` and `y0 <= y < y1` that the whole image gives.
    /// The bounds are non-negative integers; the part beyond the right and
    /// bottom border is ignored.
    ///
    /// Throws a JS error string as `detect` does, and unless `0 <= x0 < x1` and
    /// `0 <= y0 < y1`.
    #[wasm_bindgen(js_name = detectRoi)]
    #[allow(clippy::too_many_arguments)]
    pub fn detect_roi(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let roi = roi([x0, y0, x1, y1]).map_err(JsValue::from)?;
        self.detect_in(pixels, width, height, Some(roi))
    }

    /// Detect corners from RGBA pixels (e.g. from canvas `getImageData`).
    ///
    /// Converts to grayscale internally, then detects. Throws if the buffer
    /// length does not match `4 * width * height`.
    pub fn detect_rgba(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let gray = rgba_to_gray(pixels, width, height).map_err(JsValue::from)?;
        self.detect(&gray, width, height)
    }

    /// Camel-case alias for JavaScript callers.
    #[wasm_bindgen(js_name = detectRgba)]
    pub fn detect_rgba_alias(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        self.detect_rgba(pixels, width, height)
    }

    /// `detectRoi` on RGBA pixels, converted to grayscale as `detectRgba`
    /// does. Throws if the buffer length does not match `4 * width * height`.
    #[wasm_bindgen(js_name = detectRgbaRoi)]
    #[allow(clippy::too_many_arguments)]
    pub fn detect_rgba_roi(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let gray = rgba_to_gray(pixels, width, height).map_err(JsValue::from)?;
        self.detect_roi(&gray, width, height, x0, y0, x1, y1)
    }

    // ---- Diagnostics ----

    /// Detect corners in grayscale pixels and report how many candidates there
    /// were, and how many each stage dropped. Throws if the buffer length does
    /// not match `width * height`.
    #[wasm_bindgen(js_name = diagnosticsReport)]
    pub fn diagnostics_report(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<DetectionReport, JsValue> {
        self.inner
            .diagnostics()
            .report_u8(pixels, width, height)
            .map(DetectionReport)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// `diagnosticsReport` for RGBA pixels (e.g. from canvas `getImageData`).
    /// Throws if the buffer length does not match `4 * width * height`.
    #[wasm_bindgen(js_name = diagnosticsReportRgba)]
    pub fn diagnostics_report_rgba(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<DetectionReport, JsValue> {
        let gray = rgba_to_gray(pixels, width, height).map_err(JsValue::from)?;
        self.diagnostics_report(&gray, width, height)
    }

    /// The response map the detector searches in grayscale pixels, at
    /// the resolution the config searches. Throws if the buffer
    /// length does not match `width * height`.
    #[wasm_bindgen(js_name = diagnosticsResponseMap)]
    pub fn diagnostics_response_map(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<SearchedResponse, JsValue> {
        self.inner
            .diagnostics()
            .response_map_u8(pixels, width, height)
            .map(SearchedResponse)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// `diagnosticsResponseMap` for RGBA pixels (e.g. from canvas
    /// `getImageData`). Throws if the buffer length does not match
    /// `4 * width * height`.
    #[wasm_bindgen(js_name = diagnosticsResponseMapRgba)]
    pub fn diagnostics_response_map_rgba(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<SearchedResponse, JsValue> {
        let gray = rgba_to_gray(pixels, width, height).map_err(JsValue::from)?;
        self.diagnostics_response_map(&gray, width, height)
    }
}

impl ChessDetector {
    /// Detect in `roi`, or in the whole image.
    fn detect_in(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        roi: Option<Roi>,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let corners = match roi {
            Some(roi) => self.inner.detect_u8_roi(pixels, width, height, roi),
            None => self.inner.detect_u8(pixels, width, height),
        }
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(corners_to_f32_array(&corners))
    }
}

/// Flat array stride per corner: `[x, y, response,
/// axis0_angle, axis0_fitStdError, axis1_angle, axis1_fitStdError]`. Each
/// `*_fitStdError` is the least-squares standard error of the axis fit in
/// radians, a fit-quality score, not a calibrated error bound.
///
/// When the orientation fit is skipped (`orientationMethod` is `undefined`),
/// the four axis values are `NaN` for every corner; the stride is unchanged.
const CORNER_STRIDE: usize = 7;

fn corners_to_f32_array(corners: &[chess_corners::CornerDescriptor]) -> js_sys::Float32Array {
    let mut flat = Vec::with_capacity(corners.len() * CORNER_STRIDE);
    for c in corners {
        flat.push(c.x);
        flat.push(c.y);
        flat.push(c.response);
        // `axes` is `None` when orientation was skipped; emit NaN so the
        // 7-wide stride stays constant.
        match c.axes {
            Some(axes) => {
                flat.push(axes[0].angle);
                flat.push(axes[0].fit_std_error);
                flat.push(axes[1].angle);
                flat.push(axes[1].fit_std_error);
            }
            None => flat.extend_from_slice(&[f32::NAN; 4]),
        }
    }
    let arr = js_sys::Float32Array::new_with_length(flat.len() as u32);
    arr.copy_from(&flat);
    arr
}

// Helper used by `lib.rs` to wrap a Rust facade `DetectorConfig` value
// in a fresh JS-facing wrapper. The returned wrapper owns brand-new
// cells (not shared with the source value) — this is intentional for
// `getConfig()` snapshot semantics.
impl DetectorConfig {
    pub(crate) fn from_inner_for_js(inner: chess_corners::DetectorConfig) -> Self {
        Self::from_value_pub(inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_to_gray_checks_the_buffer_length() {
        let rgba = [255, 255, 255, 0, 0, 0, 0, 255, 100, 100, 100, 9];
        assert_eq!(rgba_to_gray(&rgba, 3, 1).unwrap(), [255, 0, 100]);
        assert!(rgba_to_gray(&[], 0, 7).unwrap().is_empty());
        // Short, long, and sizes whose product wraps to zero in 32 or 64 bits.
        for (w, h) in [(3, 2), (2, 1), (1 << 16, 1 << 16), (1 << 31, 1 << 31)] {
            let err = rgba_to_gray(&rgba, w, h).unwrap_err();
            assert!(err.contains("RGBA buffer holds 12 bytes"), "{err}");
            assert!(rgba_to_gray(&[], w, h).is_err());
        }
    }
}
