//! WebAssembly bindings for the ChESS / Radon corner detector.
//!
//! Construct a typed [`DetectorConfig`] (with nested [`DetectionStrategy`],
//! [`ChessConfig`] / [`RadonConfig`], [`ImageRefiner`],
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
//! cfg.strategy.chess.ring = ChessRing.Broad;             // propagates
//! cfg.strategy.chess.centerOfMass.radius = 3;            // propagates
//! cfg.detection.nmsRadius = 3;                           // propagates
//! cfg.multiscale = MultiscaleConfig.pyramid(4, 64, 3);   // propagates
//! ```
//!
//! The optional image refiner is a detector-independent value set with a
//! builder:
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

pub mod config;
mod diagnostics;

use chess_corners::{
    diagnostics::ResponseMap, Detector as RsDetector, DetectorConfig as RsDetectorConfig, Roi,
};
use wasm_bindgen::prelude::*;

pub use crate::config::{
    CenterOfMassConfig, ChessConfig, ChessRing, DetectionParams, DetectionStrategy, DetectorConfig,
    ImageRefiner, MultiscaleConfig, OnRefinerReject, OrientationMethod, PeakFitMode, RadonConfig,
    SaddlePointConfig, Uncertainty, UpscaleConfig,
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

/// Estimate the standard deviation of the pixel noise of an 8-bit
/// grayscale image (`width * height` bytes, row-major), in gray levels:
/// the per-image estimate the detector uses to express position
/// covariances under `Uncertainty.propagated()` without a known σ.
/// Returns `undefined` when the
/// image is smaller than 4×4 or has too few structure-free areas. Throws
/// if the buffer length does not match `width * height`.
///
/// @deprecated It serves only the deprecated `Uncertainty` setting.
#[wasm_bindgen]
#[allow(deprecated)]
pub fn estimate_noise_sigma(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Option<f32>, JsValue> {
    chess_corners::estimate_noise_sigma_u8(pixels, width, height)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Camel-case alias for [`estimate_noise_sigma`].
///
/// @deprecated It serves only the deprecated `Uncertainty` setting.
#[wasm_bindgen(js_name = estimateNoiseSigma)]
pub fn estimate_noise_sigma_alias(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Option<f32>, JsValue> {
    estimate_noise_sigma(pixels, width, height)
}

/// [`estimate_noise_sigma`] on RGBA pixels (e.g. from canvas
/// `getImageData`), converted to grayscale exactly as `detectRgba` does,
/// so the value matches the one that detection uses. Throws if the buffer
/// length does not match `4 * width * height`.
///
/// @deprecated It serves only the deprecated `Uncertainty` setting.
#[wasm_bindgen]
pub fn estimate_noise_sigma_rgba(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Option<f32>, JsValue> {
    let gray = rgba_to_gray(pixels, width, height).map_err(JsValue::from)?;
    estimate_noise_sigma(&gray, width, height)
}

/// Camel-case alias for [`estimate_noise_sigma_rgba`].
///
/// @deprecated It serves only the deprecated `Uncertainty` setting.
#[wasm_bindgen(js_name = estimateNoiseSigmaRgba)]
pub fn estimate_noise_sigma_rgba_alias(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Option<f32>, JsValue> {
    estimate_noise_sigma_rgba(pixels, width, height)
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

/// Stateful ChESS / Radon corner detector for use from JavaScript.
///
/// Holds configuration and reusable pyramid buffers so that repeated
/// calls (e.g. from a webcam feed) avoid re-allocating intermediate
/// storage.
#[non_exhaustive]
#[wasm_bindgen]
pub struct ChessDetector {
    inner: RsDetector,
    last_response: Option<ResponseMap>,
    last_radon_response: Option<ResponseMap>,
    /// Working-to-input scale factor cached at the moment
    /// `diagnostics_radon_heatmap` produced `last_radon_response`.
    /// Returning a cached value (instead of recomputing from the live
    /// config) keeps `diagnostics_radon_heatmap_width` / `_height` /
    /// `_scale` mutually consistent if the caller mutates the
    /// detector's upscale or the Radon `image_upsample` between the
    /// heatmap call and the accessor calls. `0` until the first
    /// heatmap is computed.
    last_radon_scale: u32,
    /// Position covariance of the corners returned by the most recent
    /// `detect` call, stride [`COVARIANCE_STRIDE`].
    last_position_covariance: Vec<f32>,
    /// Image noise σ behind `last_position_covariance`.
    last_noise_sigma: Option<f32>,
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
            last_response: None,
            last_radon_response: None,
            last_radon_scale: 0,
            last_position_covariance: Vec::new(),
            last_noise_sigma: None,
        }
    }

    /// Create a detector with a three-level ChESS pyramid and no image
    /// refiner.
    ///
    /// @deprecated Use `new ChessDetector()`, or
    /// `ChessDetector.withConfig(DetectorConfig.fast())` for chessboards with
    /// squares of 14 px or more. To keep this exact config, use
    /// `ChessDetector.withConfig(DetectorConfig.chess().withMultiscale(MultiscaleConfig.pyramidDefault()))`.
    pub fn multiscale() -> Self {
        Self {
            inner: RsDetector::new(DetectorConfig::chess_multiscale().snapshot())
                .expect("the preset is always valid"),
            last_response: None,
            last_radon_response: None,
            last_radon_scale: 0,
            last_position_covariance: Vec::new(),
            last_noise_sigma: None,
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
        Ok(Self {
            inner,
            last_response: None,
            last_radon_response: None,
            last_radon_scale: 0,
            last_position_covariance: Vec::new(),
            last_noise_sigma: None,
        })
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
        // Covariances of a detection under the previous config no longer
        // describe this detector's output.
        self.clear_uncertainty();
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
    /// `x0 <= x < x1` and `y0 <= y < y1` that the whole image gives. With Radon
    /// a few can differ; the section on regions of interest in the book lists
    /// the limits. The bounds are non-negative integers; the part beyond the
    /// right and bottom border is ignored.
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
        self.clear_uncertainty();
        let roi = roi([x0, y0, x1, y1]).map_err(JsValue::from)?;
        self.detect_in(pixels, width, height, Some(roi))
    }

    /// Position covariance of the corners returned by the most recent
    /// `detect` / `detectRgba` call, in the same order: a `Float32Array`
    /// with stride 3 per corner, `[xx, xy, yy, ...]`, in px². All three are
    /// `NaN` for a corner without one — every localizer reports it under
    /// `Uncertainty.propagated()`; none does under `Uncertainty.off()` (the
    /// default), and on upscaled input only an image refiner does. Empty
    /// before the first detection, after a failed one, and after
    /// `applyConfig`.
    ///
    /// @deprecated The position covariance does not tell accurate corners from
    /// inaccurate ones. Use one constant: the localization error of the
    /// saddle-point refiner is about 0.05 px per axis on real images.
    /// Reprojection residuals are larger; take their scale from your own fit.
    #[wasm_bindgen(js_name = positionCovariance)]
    pub fn position_covariance(&self) -> js_sys::Float32Array {
        let arr = js_sys::Float32Array::new_with_length(self.last_position_covariance.len() as u32);
        arr.copy_from(&self.last_position_covariance);
        arr
    }

    /// Image noise σ in gray levels that [`Self::position_covariance`] was
    /// computed with: the known σ of `Uncertainty.propagated(sigma)`,
    /// otherwise the per-image estimate (what `estimateNoiseSigma` returns
    /// for the same image). `undefined` when no corner of the most recent
    /// detection has a covariance (`Uncertainty.off()`, the default, or
    /// upscaled input without an image refiner) or the
    /// estimate declined; also before the first detection, after a failed
    /// one, and after `applyConfig`.
    ///
    /// @deprecated It serves only the deprecated `Uncertainty` setting.
    #[wasm_bindgen(js_name = noiseSigma)]
    pub fn noise_sigma(&self) -> Option<f32> {
        self.last_noise_sigma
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
        self.clear_uncertainty();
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
        self.clear_uncertainty();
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

    /// The response map the detector searches in grayscale pixels: ChESS or
    /// Radon, at the resolution the config searches. Throws if the buffer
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

    // ---- Deprecated: maps the detector does not always search ----

    /// The ChESS response at input resolution, whatever the config searches.
    ///
    /// @deprecated Use `diagnosticsResponseMap`.
    #[allow(deprecated)]
    pub fn diagnostics_response(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let resp = self
            .inner
            .diagnostics()
            .chess_response_u8(pixels, width, height)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let arr = js_sys::Float32Array::new_with_length(resp.data().len() as u32);
        arr.copy_from(resp.data());
        self.last_response = Some(resp);
        Ok(arr)
    }

    /// The ChESS response at input resolution, whatever the config searches.
    ///
    /// @deprecated Use `diagnosticsResponseMap`.
    #[wasm_bindgen(js_name = diagnosticsResponse)]
    pub fn diagnostics_response_alias(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        self.diagnostics_response(pixels, width, height)
    }

    /// `diagnosticsResponse` for RGBA pixels.
    ///
    /// @deprecated Use `diagnosticsResponseMapRgba`.
    pub fn diagnostics_response_rgba(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let gray = rgba_to_gray(pixels, width, height).map_err(JsValue::from)?;
        self.diagnostics_response(&gray, width, height)
    }

    /// `diagnosticsResponse` for RGBA pixels.
    ///
    /// @deprecated Use `diagnosticsResponseMapRgba`.
    #[wasm_bindgen(js_name = diagnosticsResponseRgba)]
    pub fn diagnostics_response_rgba_alias(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        self.diagnostics_response_rgba(pixels, width, height)
    }

    /// Width of the last `diagnosticsResponse` map.
    ///
    /// @deprecated Use `width` of the `diagnosticsResponseMap` result.
    pub fn diagnostics_response_width(&self) -> u32 {
        self.last_response.as_ref().map_or(0, |r| r.width() as u32)
    }

    /// Width of the last `diagnosticsResponse` map.
    ///
    /// @deprecated Use `width` of the `diagnosticsResponseMap` result.
    #[wasm_bindgen(js_name = diagnosticsResponseWidth)]
    pub fn diagnostics_response_width_alias(&self) -> u32 {
        self.diagnostics_response_width()
    }

    /// Height of the last `diagnosticsResponse` map.
    ///
    /// @deprecated Use `height` of the `diagnosticsResponseMap` result.
    pub fn diagnostics_response_height(&self) -> u32 {
        self.last_response.as_ref().map_or(0, |r| r.height() as u32)
    }

    /// Height of the last `diagnosticsResponse` map.
    ///
    /// @deprecated Use `height` of the `diagnosticsResponseMap` result.
    #[wasm_bindgen(js_name = diagnosticsResponseHeight)]
    pub fn diagnostics_response_height_alias(&self) -> u32 {
        self.diagnostics_response_height()
    }

    /// The Radon response at `upscale * imageUpsample` pixels per input pixel,
    /// whatever the strategy and pyramid of the config.
    ///
    /// @deprecated Use `diagnosticsResponseMap`.
    #[allow(deprecated)]
    pub fn diagnostics_radon_heatmap(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let resp = self
            .inner
            .diagnostics()
            .radon_heatmap_u8(pixels, width, height)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let arr = js_sys::Float32Array::new_with_length(resp.data().len() as u32);
        arr.copy_from(resp.data());
        // Cache the scale alongside the response so the three
        // accessors (width / height / scale) stay mutually consistent
        // even if the caller mutates upscale / Radon image_upsample
        // after this call.
        let upscale = self.inner.config().upscale.effective_factor().max(1);
        let radon_up = self
            .inner
            .config()
            .radon_detector_params()
            .image_upsample
            .clamp(1, 2);
        self.last_radon_scale = upscale * radon_up;
        self.last_radon_response = Some(resp);
        Ok(arr)
    }

    /// The Radon response at `upscale * imageUpsample` pixels per input pixel,
    /// whatever the strategy and pyramid of the config.
    ///
    /// @deprecated Use `diagnosticsResponseMap`.
    #[wasm_bindgen(js_name = diagnosticsRadonHeatmap)]
    pub fn diagnostics_radon_heatmap_alias(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        self.diagnostics_radon_heatmap(pixels, width, height)
    }

    /// `diagnosticsRadonHeatmap` for RGBA pixels.
    ///
    /// @deprecated Use `diagnosticsResponseMapRgba`.
    pub fn diagnostics_radon_heatmap_rgba(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let gray = rgba_to_gray(pixels, width, height).map_err(JsValue::from)?;
        self.diagnostics_radon_heatmap(&gray, width, height)
    }

    /// `diagnosticsRadonHeatmap` for RGBA pixels.
    ///
    /// @deprecated Use `diagnosticsResponseMapRgba`.
    #[wasm_bindgen(js_name = diagnosticsRadonHeatmapRgba)]
    pub fn diagnostics_radon_heatmap_rgba_alias(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<js_sys::Float32Array, JsValue> {
        self.diagnostics_radon_heatmap_rgba(pixels, width, height)
    }

    /// Width of the last `diagnosticsRadonHeatmap` map.
    ///
    /// @deprecated Use `width` of the `diagnosticsResponseMap` result.
    pub fn diagnostics_radon_heatmap_width(&self) -> u32 {
        self.last_radon_response
            .as_ref()
            .map_or(0, |r| r.width() as u32)
    }

    /// Width of the last `diagnosticsRadonHeatmap` map.
    ///
    /// @deprecated Use `width` of the `diagnosticsResponseMap` result.
    #[wasm_bindgen(js_name = diagnosticsRadonHeatmapWidth)]
    pub fn diagnostics_radon_heatmap_width_alias(&self) -> u32 {
        self.diagnostics_radon_heatmap_width()
    }

    /// Height of the last `diagnosticsRadonHeatmap` map.
    ///
    /// @deprecated Use `height` of the `diagnosticsResponseMap` result.
    pub fn diagnostics_radon_heatmap_height(&self) -> u32 {
        self.last_radon_response
            .as_ref()
            .map_or(0, |r| r.height() as u32)
    }

    /// Height of the last `diagnosticsRadonHeatmap` map.
    ///
    /// @deprecated Use `height` of the `diagnosticsResponseMap` result.
    #[wasm_bindgen(js_name = diagnosticsRadonHeatmapHeight)]
    pub fn diagnostics_radon_heatmap_height_alias(&self) -> u32 {
        self.diagnostics_radon_heatmap_height()
    }

    /// Map pixels per input pixel of the last `diagnosticsRadonHeatmap` map,
    /// `0` before the first.
    ///
    /// @deprecated Use `scale` of the `diagnosticsResponseMap` result.
    pub fn diagnostics_radon_heatmap_scale(&self) -> u32 {
        self.last_radon_scale
    }

    /// Map pixels per input pixel of the last `diagnosticsRadonHeatmap` map,
    /// `0` before the first.
    ///
    /// @deprecated Use `scale` of the `diagnosticsResponseMap` result.
    #[wasm_bindgen(js_name = diagnosticsRadonHeatmapScale)]
    pub fn diagnostics_radon_heatmap_scale_alias(&self) -> u32 {
        self.diagnostics_radon_heatmap_scale()
    }
}

impl ChessDetector {
    /// Detect in `roi`, or in the whole image.
    #[allow(deprecated)]
    fn detect_in(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        roi: Option<Roi>,
    ) -> Result<js_sys::Float32Array, JsValue> {
        // Cleared first, so a failed detection leaves no stale covariances.
        self.clear_uncertainty();
        let corners = match roi {
            Some(roi) => self.inner.detect_u8_roi(pixels, width, height, roi),
            None => self.inner.detect_u8(pixels, width, height),
        }
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
        flatten_covariances(&corners, &mut self.last_position_covariance);
        self.last_noise_sigma = self.inner.last_noise_sigma();
        Ok(corners_to_f32_array(&corners))
    }

    /// Forget the position covariances and noise σ of the last detection.
    fn clear_uncertainty(&mut self) {
        self.last_position_covariance.clear();
        self.last_noise_sigma = None;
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

/// Stride of [`ChessDetector::position_covariance`]: `[xx, xy, yy]`.
const COVARIANCE_STRIDE: usize = 3;

/// Append each corner's position covariance as `[xx, xy, yy]` (`NaN` when
/// absent) to `out`.
#[allow(deprecated)]
fn flatten_covariances(corners: &[chess_corners::CornerDescriptor], out: &mut Vec<f32>) {
    for c in corners {
        match c.position_covariance {
            Some(p) => out.extend_from_slice(&[p.xx, p.xy, p.yy]),
            None => out.extend_from_slice(&[f32::NAN; COVARIANCE_STRIDE]),
        }
    }
}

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
    #[allow(deprecated)]
    use chess_corners::{CornerDescriptor, PositionCovariance};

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

    #[test]
    #[allow(deprecated)]
    fn covariances_flatten_with_nan_for_absent() {
        let mut with = CornerDescriptor::without_axes(1.0, 2.0, 3.0);
        with.position_covariance = Some(PositionCovariance::new(0.5, 0.1, 0.25));
        let without = CornerDescriptor::without_axes(4.0, 5.0, 6.0);
        let mut out = Vec::new();
        flatten_covariances(&[with, without], &mut out);
        assert_eq!(&out[..3], &[0.5, 0.1, 0.25]);
        assert_eq!(out.len(), 2 * COVARIANCE_STRIDE);
        assert!(out[3..].iter().all(|v| v.is_nan()));
    }
}
