//! `#[wasm_bindgen]` wrapper for the top-level `DetectorConfig`.

// The bindings offer the Radon detector and the deprecated settings until 3.0.
#![allow(deprecated)]

use chess_corners::Uncertainty as RsUncertainty;
use chess_corners::{
    DetectorConfig as RsDetectorConfig, ImageRefiner as RsImageRefiner,
    OrientationMethod as RsOrientationMethod,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

use super::multiscale::MultiscaleConfig;
use super::refiners::ImageRefiner;
use super::strategy::{DetectionParams, DetectionStrategy};
use super::uncertainty::Uncertainty;
use super::upscale::UpscaleConfig;
use super::{cell, Cell, ChessRing, OrientationMethod, PeakFitMode};

// ---------------------------------------------------------------------------
// DetectorConfig
// ---------------------------------------------------------------------------

/// High-level detector configuration. Mirrors
/// [`chess_corners::DetectorConfig`].
///
/// Build one with a preset and tweak only the fields you need:
/// `DetectorConfig.fast()`, `.balanced()` (the default) and `.thorough()` are
/// the ChESS detector at three speed/accuracy levels, `.chess()` is that
/// detector without an image refiner.
#[non_exhaustive]
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct DetectorConfig {
    strategy: DetectionStrategy,
    threshold: f32,
    detection: DetectionParams,
    multiscale: MultiscaleConfig,
    upscale: UpscaleConfig,
    orientation_method: Cell<Option<RsOrientationMethod>>,
    merge_radius: Cell<f32>,
    uncertainty: Cell<RsUncertainty>,
    refiner: Cell<Option<RsImageRefiner>>,
}

impl DetectorConfig {
    pub(crate) fn from_value_pub(value: RsDetectorConfig) -> Self {
        Self::from_value(value)
    }

    fn from_value(value: RsDetectorConfig) -> Self {
        Self {
            strategy: DetectionStrategy::from_value(value.strategy),
            threshold: value.threshold,
            detection: DetectionParams::from_value(value.detection),
            multiscale: MultiscaleConfig::from_value(value.multiscale),
            upscale: UpscaleConfig::from_value(value.upscale),
            orientation_method: cell(value.orientation_method),
            merge_radius: cell(value.merge_radius),
            uncertainty: cell(value.uncertainty),
            refiner: cell(value.refiner),
        }
    }

    /// Parse JSON text shaped like `chess_corners::DetectorConfig` with
    /// `serde_json`, which honours the facade's `deny_unknown_fields`
    /// (`serde-wasm-bindgen` reads only the declared fields of a JS object,
    /// so it never sees an unknown key). Missing fields take their defaults.
    fn parse_json_text(json: &str) -> Result<Self, JsError> {
        serde_json::from_str::<RsDetectorConfig>(json)
            .map(Self::from_value)
            .map_err(|e| JsError::new(&format!("invalid DetectorConfig JSON: {e}")))
    }

    /// Serialize to JSON text in the shape of `chess_corners::DetectorConfig`.
    pub(crate) fn to_json_text(&self) -> Result<String, JsError> {
        config_to_json(&self.snapshot())
    }

    /// Create a deep-independent copy by round-tripping through the Rust
    /// snapshot. Used by builder methods so edits on the returned config
    /// do not alias the source's cells.
    fn deep_clone(&self) -> Self {
        Self::from_value(self.snapshot())
    }

    /// Snapshot the current state into the Rust facade
    /// [`RsDetectorConfig`] for hand-off to the detector.
    pub(crate) fn snapshot(&self) -> RsDetectorConfig {
        let mut cfg = RsDetectorConfig::default();
        cfg.strategy = self.strategy.snapshot();
        cfg.threshold = self.threshold;
        cfg.detection = self.detection.snapshot();
        cfg.multiscale = self.multiscale.snapshot();
        cfg.upscale = self.upscale.snapshot();
        cfg.orientation_method = *self.orientation_method.borrow();
        cfg.merge_radius = *self.merge_radius.borrow();
        cfg.uncertainty = *self.uncertainty.borrow();
        cfg.refiner = *self.refiner.borrow();
        cfg
    }
}

#[wasm_bindgen]
impl DetectorConfig {
    /// Construct a `DetectorConfig` with library defaults — equivalent to
    /// `DetectorConfig.balanced()`.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::from_value(RsDetectorConfig::default())
    }

    /// ChESS seeded at half resolution: the fastest level on large images, for
    /// chessboard squares of 14 px and more, ChArUco squares of 80 px and more. See
    /// <https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need>.
    /// JS: `DetectorConfig.fast()`.
    pub fn fast() -> Self {
        Self::from_value(RsDetectorConfig::fast())
    }

    /// ChESS at full resolution: the default level, for chessboard squares of
    /// 7 px and more, PuzzleBoard squares of 20 px and more, ChArUco squares of
    /// 40 px and more.
    /// JS: `DetectorConfig.balanced()`.
    pub fn balanced() -> Self {
        Self::from_value(RsDetectorConfig::balanced())
    }

    /// ChESS at double resolution: the slowest level, for chessboard squares of
    /// 5 px and more, ChArUco squares of 20 px and more. It finds smaller
    /// squares; its positions are better only beside markers and dots, and on
    /// small squares.
    /// JS: `DetectorConfig.thorough()`.
    pub fn thorough() -> Self {
        Self::from_value(RsDetectorConfig::thorough())
    }

    /// The ChESS detector alone: single-scale, absolute threshold 30.0, no
    /// image refiner. JS: `DetectorConfig.chess()`.
    pub fn chess() -> Self {
        Self::from_value(RsDetectorConfig::chess())
    }

    /// Three-level coarse-to-fine ChESS preset without an image refiner.
    /// JS: `DetectorConfig.chessMultiscale()`.
    ///
    /// @deprecated Use `DetectorConfig.balanced()`, or `DetectorConfig.fast()`
    /// for chessboards with squares of 14 px or more.
    #[wasm_bindgen(js_name = chessMultiscale)]
    pub fn chess_multiscale() -> Self {
        Self::chess().with_multiscale(&MultiscaleConfig::pyramid_default())
    }

    /// Radon detector. Its `threshold` is a fraction of the frame's maximum
    /// response.
    /// JS: `DetectorConfig.radon()`.
    ///
    /// @deprecated Use `DetectorConfig.thorough()`.
    /// <https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector>
    /// says what to set for small squares.
    pub fn radon() -> Self {
        Self::from_value(RsDetectorConfig::radon())
    }

    /// Radon seeded at half resolution. JS: `DetectorConfig.radonMultiscale()`.
    ///
    /// @deprecated Use `DetectorConfig.thorough()`.
    /// <https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector>
    /// says what to set for small squares.
    #[wasm_bindgen(js_name = radonMultiscale)]
    pub fn radon_multiscale() -> Self {
        Self::from_value(RsDetectorConfig::radon_multiscale())
    }

    // ---- JSON interchange ----

    /// Parse a `DetectorConfig` from JSON in the same shape as
    /// `schemas/detector_config.json` shipped in the npm package (the
    /// serde shape of `chess_corners::DetectorConfig`: snake_case keys,
    /// externally tagged enums such as `{"chess": {...}}`).
    ///
    /// Every field is optional; omitted fields take their library
    /// defaults, so `"{}"` yields the default config: an omitted `refiner` is
    /// the saddle-point refiner with radius 3, and `null` is none. Throws an `Error`
    /// when the text is not valid JSON (the engine's `SyntaxError`), when
    /// a key is unknown at any level (message such as ``unknown field
    /// `noise_sigma`, expected one of ...``), or when a value has the wrong
    /// type or an unknown enum variant (message such as `invalid type:
    /// string "high", expected f32`). Semantic validation (for example the
    /// allowed upscale factors) happens when the config is handed to
    /// `ChessDetector.withConfig` / `applyConfig`.
    /// JS: `DetectorConfig.fromJson('{"threshold": 40}')`.
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(json: &str) -> Result<DetectorConfig, JsValue> {
        // The host's `JSON.parse` checks the syntax first, so invalid JSON
        // surfaces as the engine's own `SyntaxError` with its position info.
        js_sys::JSON::parse(json)?;
        Ok(Self::parse_json_text(json)?)
    }

    /// Serialize this config to JSON (compact, same shape as
    /// `schemas/detector_config.json`). Round-trips through
    /// [`Self::from_json`]. JS: `JSON.parse(cfg.toJson())`.
    #[wasm_bindgen(js_name = toJson)]
    pub fn to_json(&self) -> Result<String, JsError> {
        self.to_json_text()
    }

    // ---- Chainable builder methods ----

    /// Return a copy of this config with the threshold replaced.
    /// JS: `cfg.withThreshold(100)`.
    #[wasm_bindgen(js_name = withThreshold)]
    pub fn with_threshold(&self, threshold: f32) -> Self {
        let mut out = self.deep_clone();
        out.threshold = threshold;
        out
    }

    /// Return a copy of this config with the multiscale setting replaced.
    /// JS: `cfg.withMultiscale(MultiscaleConfig.singleScale())`.
    #[wasm_bindgen(js_name = withMultiscale)]
    pub fn with_multiscale(&self, multiscale: &MultiscaleConfig) -> Self {
        let mut out = self.deep_clone();
        out.set_multiscale(multiscale);
        out
    }

    /// Return a copy of this config with the upscale setting replaced.
    /// JS: `cfg.withUpscale(UpscaleConfig.fixed(2))`.
    #[wasm_bindgen(js_name = withUpscale)]
    pub fn with_upscale(&self, upscale: &UpscaleConfig) -> Self {
        let mut out = self.deep_clone();
        out.set_upscale(upscale);
        out
    }

    /// Return a copy of this config with the orientation method replaced.
    /// JS: `cfg.withOrientationMethod(OrientationMethod.DiskFit)`.
    #[wasm_bindgen(js_name = withOrientationMethod)]
    pub fn with_orientation_method(&self, method: OrientationMethod) -> Self {
        let mut out = self.deep_clone();
        out.set_orientation_method(Some(method));
        out
    }

    /// Return a copy of this config with the per-corner orientation fit
    /// skipped. Detection still yields positions and responses, but the
    /// four axis values per corner are `NaN`. JS: `cfg.withoutOrientation()`.
    #[wasm_bindgen(js_name = withoutOrientation)]
    pub fn without_orientation(&self) -> Self {
        let mut out = self.deep_clone();
        out.set_orientation_method(None);
        out
    }

    /// Return a copy of this config with the merge radius replaced.
    /// JS: `cfg.withMergeRadius(5.0)`.
    ///
    /// @deprecated 3.0 fixes it at 3 px: where another value finds more corners on
    /// real images, it adds false ones, or another preset finds more.
    #[wasm_bindgen(js_name = withMergeRadius)]
    pub fn with_merge_radius(&self, radius: f32) -> Self {
        let mut out = self.deep_clone();
        out.set_merge_radius(radius);
        out
    }

    /// Return a copy of this config with the position uncertainty (and its
    /// noise level) replaced.
    /// JS: `cfg.withUncertainty(Uncertainty.propagated())`, or
    /// `Uncertainty.propagated(1.2)` for a known noise σ.
    ///
    /// @deprecated The position covariance does not tell accurate corners from
    /// inaccurate ones. Use one constant: the localization error of the
    /// saddle-point refiner is about 0.05 px per axis on real images.
    /// Reprojection residuals are larger; take their scale from your own fit.
    #[wasm_bindgen(js_name = withUncertainty)]
    pub fn with_uncertainty(&self, uncertainty: &Uncertainty) -> Self {
        let mut out = self.deep_clone();
        out.set_uncertainty(uncertainty);
        out
    }

    /// Return a copy of this config with the image refiner replaced.
    /// JS: `cfg.withRefiner(ImageRefiner.saddlePoint())`.
    #[wasm_bindgen(js_name = withRefiner)]
    pub fn with_refiner(&self, refiner: &ImageRefiner) -> Self {
        let out = self.deep_clone();
        *out.refiner.borrow_mut() = Some(refiner.snapshot());
        out
    }

    /// Return a copy of this config with no image refiner: corners stay
    /// at the center of mass of the detector response. JS: `cfg.withoutRefiner()`.
    #[wasm_bindgen(js_name = withoutRefiner)]
    pub fn without_refiner(&self) -> Self {
        let out = self.deep_clone();
        *out.refiner.borrow_mut() = None;
        out
    }

    /// Return a copy of this config with ChESS strategy fields patched
    /// from a plain JS options object.
    ///
    /// Accepted keys (all optional):
    /// - `ring`: `ChessRing`
    ///
    /// Unknown keys throw `Error("unexpected option: '<key>'")`.
    /// JS: `cfg.withChess({ ring: ChessRing.Broad })`.
    ///
    /// @deprecated Its one option, `ring`, goes: 3.0 keeps the canonical ring only.
    /// Set `cfg.strategy.chess.onRefinerReject` directly.
    #[wasm_bindgen(js_name = withChess)]
    pub fn with_chess(&self, opts: &js_sys::Object) -> Result<DetectorConfig, JsValue> {
        let mut out = self.deep_clone();
        // Ensure the strategy is Chess; switch if currently Radon.
        if out.strategy.kind() != "chess" {
            out.strategy.use_chess();
        }
        let keys = js_sys::Object::keys(opts);
        for i in 0..keys.length() {
            let key = keys.get(i);
            let key_str = key.as_string().unwrap_or_default();
            let val = js_sys::Reflect::get(opts, &key)?;
            match key_str.as_str() {
                "ring" => {
                    let disc = val
                        .as_f64()
                        .ok_or_else(|| JsValue::from_str("ring must be a ChessRing enum value"))?
                        as u8;
                    let ring = if disc == ChessRing::Broad as u8 {
                        ChessRing::Broad
                    } else {
                        ChessRing::Canonical
                    };
                    out.strategy.chess().set_ring(ring);
                }
                other => {
                    return Err(JsValue::from_str(&format!("unexpected option: '{other}'")));
                }
            }
        }
        Ok(out)
    }

    /// Return a copy of this config with Radon strategy fields patched
    /// from a plain JS options object. The threshold is kept: start from
    /// `DetectorConfig.radon()`, or set it to a fraction too, because a
    /// detector rejects a ChESS threshold above 1 under Radon.
    ///
    /// Accepted keys (all optional):
    /// - `rayRadius`: integer
    /// - `imageUpsample`: integer
    /// - `responseBlurRadius`: integer
    /// - `peakFit`: `PeakFitMode`
    ///
    /// Unknown keys throw `Error("unexpected option: '<key>'")`.
    /// JS: `cfg.withRadon({ rayRadius: 6, imageUpsample: 2, responseBlurRadius: 1, peakFit: PeakFitMode.Gaussian })`.
    ///
    /// @deprecated Use `DetectorConfig.thorough()`.
    /// <https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector>
    /// says what to set for small squares.
    #[wasm_bindgen(js_name = withRadon)]
    pub fn with_radon(&self, opts: &js_sys::Object) -> Result<DetectorConfig, JsValue> {
        let mut out = self.deep_clone();
        // Ensure the strategy is Radon; switch if currently Chess.
        if out.strategy.kind() != "radon" {
            out.strategy.use_radon();
        }
        let keys = js_sys::Object::keys(opts);
        for i in 0..keys.length() {
            let key = keys.get(i);
            let key_str = key.as_string().unwrap_or_default();
            let val = js_sys::Reflect::get(opts, &key)?;
            match key_str.as_str() {
                "rayRadius" => {
                    let r = val
                        .as_f64()
                        .ok_or_else(|| JsValue::from_str("rayRadius must be a number"))?
                        as u32;
                    out.strategy.radon().set_ray_radius(r);
                }
                "imageUpsample" => {
                    let r = val
                        .as_f64()
                        .ok_or_else(|| JsValue::from_str("imageUpsample must be a number"))?
                        as u32;
                    out.strategy.radon().set_image_upsample(r);
                }
                "responseBlurRadius" => {
                    let r = val
                        .as_f64()
                        .ok_or_else(|| JsValue::from_str("responseBlurRadius must be a number"))?
                        as u32;
                    out.strategy.radon().set_response_blur_radius(r);
                }
                "peakFit" => {
                    let disc = val.as_f64().ok_or_else(|| {
                        JsValue::from_str("peakFit must be a PeakFitMode enum value")
                    })? as u8;
                    let mode = if disc == PeakFitMode::Gaussian as u8 {
                        PeakFitMode::Gaussian
                    } else {
                        PeakFitMode::Parabolic
                    };
                    out.strategy.radon().set_peak_fit(mode);
                }
                other => {
                    return Err(JsValue::from_str(&format!("unexpected option: '{other}'")));
                }
            }
        }
        Ok(out)
    }

    /// Return a copy of this config with the shared detection params
    /// (NMS / clustering thresholds honoured by both strategies) patched
    /// from a plain JS options object.
    ///
    /// Accepted keys (all optional):
    /// - `nmsRadius`: integer
    /// - `minClusterSize`: integer
    ///
    /// Unknown keys throw `Error("unexpected option: '<key>'")`.
    /// JS: `cfg.withDetection({ nmsRadius: 4, minClusterSize: 2 })`.
    ///
    /// @deprecated 3.0 fixes `nmsRadius` and `minClusterSize` at 2: where another
    /// value finds more corners on real images, it adds false ones, or another
    /// preset finds more.
    #[wasm_bindgen(js_name = withDetection)]
    pub fn with_detection(&self, opts: &js_sys::Object) -> Result<DetectorConfig, JsValue> {
        let out = self.deep_clone();
        let keys = js_sys::Object::keys(opts);
        for i in 0..keys.length() {
            let key = keys.get(i);
            let key_str = key.as_string().unwrap_or_default();
            let val = js_sys::Reflect::get(opts, &key)?;
            match key_str.as_str() {
                "nmsRadius" => {
                    let r = val
                        .as_f64()
                        .ok_or_else(|| JsValue::from_str("nmsRadius must be a number"))?
                        as u32;
                    out.detection().set_nms_radius(r);
                }
                "minClusterSize" => {
                    let r = val
                        .as_f64()
                        .ok_or_else(|| JsValue::from_str("minClusterSize must be a number"))?
                        as u32;
                    out.detection().set_min_cluster_size(r);
                }
                other => {
                    return Err(JsValue::from_str(&format!("unexpected option: '{other}'")));
                }
            }
        }
        Ok(out)
    }

    // ---- Top-level fields ----

    #[wasm_bindgen(getter)]
    pub fn strategy(&self) -> DetectionStrategy {
        self.strategy.clone()
    }
    #[wasm_bindgen(setter)]
    pub fn set_strategy(&mut self, v: &DetectionStrategy) {
        self.strategy.copy_from(v);
    }

    #[wasm_bindgen(getter)]
    pub fn threshold(&self) -> f32 {
        self.threshold
    }
    #[wasm_bindgen(setter)]
    pub fn set_threshold(&mut self, v: f32) {
        self.threshold = v;
    }

    /// Shared NMS / clustering thresholds. Returns a wrapper backed by
    /// the same cells as the parent; edits propagate without a
    /// round-trip.
    ///
    /// @deprecated 3.0 fixes `nmsRadius` and `minClusterSize` at 2: where another
    /// value finds more corners on real images, it adds false ones, or another
    /// preset finds more.
    #[wasm_bindgen(getter)]
    pub fn detection(&self) -> DetectionParams {
        self.detection.clone()
    }
    #[wasm_bindgen(setter)]
    pub fn set_detection(&mut self, v: &DetectionParams) {
        self.detection.copy_from(v);
    }

    /// Coarse-to-fine multiscale configuration. Returns a wrapper
    /// backed by the same cells as the parent; edits propagate
    /// without a round-trip.
    #[wasm_bindgen(getter)]
    pub fn multiscale(&self) -> MultiscaleConfig {
        self.multiscale.clone()
    }
    #[wasm_bindgen(setter)]
    pub fn set_multiscale(&mut self, v: &MultiscaleConfig) {
        self.multiscale.copy_from(v);
    }

    /// Pre-pipeline integer upscaling configuration.
    #[wasm_bindgen(getter)]
    pub fn upscale(&self) -> UpscaleConfig {
        self.upscale.clone()
    }
    #[wasm_bindgen(setter)]
    pub fn set_upscale(&mut self, v: &UpscaleConfig) {
        self.upscale.copy_from(v);
    }

    #[wasm_bindgen(getter, js_name = orientationMethod)]
    pub fn orientation_method(&self) -> Option<OrientationMethod> {
        (*self.orientation_method.borrow()).map(Into::into)
    }
    #[wasm_bindgen(setter, js_name = orientationMethod)]
    pub fn set_orientation_method(&mut self, v: Option<OrientationMethod>) {
        *self.orientation_method.borrow_mut() = v.map(Into::into);
    }

    /// Duplicate-suppression radius in pixels.
    ///
    /// @deprecated 3.0 fixes it at 3 px: where another value finds more corners on
    /// real images, it adds false ones, or another preset finds more.
    #[wasm_bindgen(getter, js_name = mergeRadius)]
    pub fn merge_radius(&self) -> f32 {
        *self.merge_radius.borrow()
    }
    #[wasm_bindgen(setter, js_name = mergeRadius)]
    pub fn set_merge_radius(&mut self, v: f32) {
        *self.merge_radius.borrow_mut() = v;
    }

    /// Position uncertainty and its noise level: `Uncertainty.off()`
    /// (default) reports no position covariance,
    /// `Uncertainty.propagated(sigma?)` reports one per corner. JSON:
    /// `"uncertainty": "off"`, `{"propagated": {"noise": "estimate"}}` or
    /// `{"propagated": {"noise": {"known": 1.2}}}`.
    ///
    /// @deprecated The position covariance does not tell accurate corners from
    /// inaccurate ones. Use one constant: the localization error of the
    /// saddle-point refiner is about 0.05 px per axis on real images.
    /// Reprojection residuals are larger; take their scale from your own fit.
    #[wasm_bindgen(getter)]
    pub fn uncertainty(&self) -> Result<Uncertainty, JsError> {
        Uncertainty::try_from(*self.uncertainty.borrow())
    }
    #[wasm_bindgen(setter)]
    pub fn set_uncertainty(&mut self, v: &Uncertainty) {
        *self.uncertainty.borrow_mut() = v.snapshot();
    }

    /// Optional image refiner, or `undefined` when corners stay at the
    /// center of mass of the detector response. JSON: `"refiner": null` or `{"saddle_point": {...}}`. Set
    /// it with `withRefiner` / `withoutRefiner`.
    #[wasm_bindgen(getter)]
    pub fn refiner(&self) -> Result<Option<ImageRefiner>, JsError> {
        (*self.refiner.borrow())
            .map(ImageRefiner::try_from)
            .transpose()
    }
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `serde-wasm-bindgen` errors display as `Error: <message>`; drop the prefix.
fn error_text(e: &serde_wasm_bindgen::Error) -> String {
    let text = e.to_string();
    text.strip_prefix("Error: ")
        .map_or(text.clone(), str::to_owned)
}

/// Serialize a facade config to JSON text via `serde-wasm-bindgen` and the
/// host's `JSON.stringify`. An absent refiner or orientation method is an
/// explicit `null`: [`DetectorConfig::from_json`] reads a missing key as the
/// default.
///
/// `serde-wasm-bindgen` widens `f32` to `f64`, so `0.28_f32` would print as
/// `0.2800000011920929`. [`shorten_f32`] restores the shortest decimal that
/// still names the same `f32`, matching the committed JSON Schema defaults.
pub(crate) fn config_to_json(cfg: &RsDetectorConfig) -> Result<String, JsError> {
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_missing_as_null(true);
    let value = cfg.serialize(&serializer).map_err(|e| {
        JsError::new(&format!(
            "failed to serialize DetectorConfig: {}",
            error_text(&e)
        ))
    })?;
    shorten_f32(&value);
    let text = js_sys::JSON::stringify(&value)
        .map_err(|_| JsError::new("failed to serialize DetectorConfig: JSON.stringify threw"))?;
    Ok(String::from(text))
}

/// Recursively replace each non-integer number that is exactly an `f32`
/// with the shortest decimal string (<= 9 significant digits) that parses
/// back to the same `f32`. Config values are plain objects and scalars.
fn shorten_f32(value: &JsValue) {
    if !value.is_object() {
        return;
    }
    let keys = js_sys::Object::keys(value.unchecked_ref::<js_sys::Object>());
    for i in 0..keys.length() {
        let key = keys.get(i);
        let Ok(child) = js_sys::Reflect::get(value, &key) else {
            continue;
        };
        if let Some(n) = child.as_f64() {
            if let Some(short) = shortest_f32_decimal(n) {
                let _ = js_sys::Reflect::set(value, &key, &JsValue::from_f64(short));
            }
        } else {
            shorten_f32(&child);
        }
    }
}

fn shortest_f32_decimal(n: f64) -> Option<f64> {
    let as_f32 = n as f32;
    if !n.is_finite() || n.fract() == 0.0 || f64::from(as_f32) != n {
        return None;
    }
    let num = js_sys::Number::from(n);
    (1..=9u8).find_map(|digits| {
        let text = num.to_precision(digits).ok()?;
        let candidate = js_sys::parse_float(&String::from(text));
        (candidate as f32 == as_f32).then_some(candidate)
    })
}

#[cfg(test)]
mod json_tests {
    //! Off-wasm tests pin the serde contract that `fromJson` / `toJson`
    //! delegate to (the glue itself needs a JS host; it is exercised by
    //! `crates/chess-corners-wasm/tests/smoke.mjs` against the built package).
    use super::*;

    fn presets() -> [(&'static str, RsDetectorConfig); 6] {
        [
            ("fast", RsDetectorConfig::fast()),
            ("balanced", RsDetectorConfig::balanced()),
            ("thorough", RsDetectorConfig::thorough()),
            ("chess", RsDetectorConfig::chess()),
            ("radon", RsDetectorConfig::radon()),
            ("radon_multiscale", RsDetectorConfig::radon_multiscale()),
        ]
    }

    #[test]
    fn presets_round_trip_through_wrapper_and_json() {
        for (name, preset) in presets() {
            let snapshot = DetectorConfig::from_value(preset).snapshot();
            assert_eq!(snapshot, preset, "{name}: wrapper round trip");
            let json = serde_json::to_string(&snapshot).unwrap();
            let back: RsDetectorConfig = serde_json::from_str(&json).unwrap();
            assert_eq!(back, preset, "{name}: {json}");
        }
    }

    #[test]
    fn json_is_snake_case_externally_tagged() {
        let json = serde_json::to_value(
            DetectorConfig::from_value(RsDetectorConfig::radon_multiscale()).snapshot(),
        )
        .unwrap();
        assert!(json.get("merge_radius").is_some(), "{json}");
        assert!(json["strategy"].get("radon").is_some(), "{json}");
        assert!(json["multiscale"].get("pyramid").is_some(), "{json}");
        assert_eq!(json["upscale"], "disabled");
    }

    #[test]
    fn empty_and_partial_json_fill_defaults() {
        let empty: RsDetectorConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, RsDetectorConfig::default());
        let partial: RsDetectorConfig = serde_json::from_str(
            r#"{"threshold": 55.0, "strategy": {"radon": {"ray_radius": 6}}}"#,
        )
        .unwrap();
        assert_eq!(partial.threshold, 55.0);
        match partial.strategy {
            chess_corners::DetectionStrategy::Radon(r) => {
                assert_eq!(r.ray_radius, 6);
                assert_eq!(r.image_upsample, 2, "unspecified field keeps default");
            }
            other => panic!("expected radon strategy, got {other:?}"),
        }
    }
}
