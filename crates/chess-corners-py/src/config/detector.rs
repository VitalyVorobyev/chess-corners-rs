//! PyO3 wrapper for the top-level `DetectorConfig`.

use chess_corners::{
    ChessConfig as RsChessConfig, DetectorConfig as RsDetectorConfig,
    ImageRefiner as RsImageRefiner, MultiscaleConfig as RsMultiscaleConfig,
    OrientationMethod as RsOrientationMethod, RadonConfig as RsRadonConfig,
    Uncertainty as RsUncertainty,
};
use pyo3::exceptions::{PyDeprecationWarning, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyType};

use super::multiscale::MultiscaleConfig;
use super::parse::{
    config_error, extract_float, json_dumps, json_loads, reject_unknown_keys, require_dict, to_f32,
    ChessRing, OnRefinerReject, OrientationMethod, PeakFitMode,
};
use super::refiners::{CenterOfMassConfig, ImageRefiner};
use super::strategy::{ChessConfig, DetectionParams, DetectionStrategy, RadonConfig, StrategyKind};
use super::uncertainty::Uncertainty;
use super::upscale::UpscaleConfig;

// ---------------------------------------------------------------------------
// DetectorConfig
// ---------------------------------------------------------------------------

#[pyclass(module = "chess_corners")]
pub struct DetectorConfig {
    pub(crate) strategy: Py<DetectionStrategy>,
    pub(crate) threshold: f32,
    pub(crate) detection: Py<DetectionParams>,
    pub(crate) multiscale: Py<MultiscaleConfig>,
    pub(crate) upscale: Py<UpscaleConfig>,
    pub(crate) orientation_method: Option<RsOrientationMethod>,
    pub(crate) merge_radius: f32,
    pub(crate) uncertainty: RsUncertainty,
    pub(crate) refiner: Option<RsImageRefiner>,
}

impl DetectorConfig {
    pub(crate) fn from_rs(py: Python<'_>, src: RsDetectorConfig) -> PyResult<Self> {
        Ok(Self {
            strategy: Py::new(py, DetectionStrategy::from_rs(py, src.strategy)?)?,
            threshold: src.threshold,
            detection: Py::new(py, DetectionParams::from_rs(src.detection))?,
            multiscale: Py::new(py, MultiscaleConfig::from_rs(src.multiscale)?)?,
            upscale: Py::new(py, UpscaleConfig::from_rs(src.upscale)?)?,
            orientation_method: src.orientation_method,
            merge_radius: src.merge_radius,
            uncertainty: src.uncertainty,
            refiner: src.refiner,
        })
    }

    fn build(py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectorConfig::default())
    }

    /// Deep-clone this wrapper into a new owned `DetectorConfig`.
    fn clone_inner(&self, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, self.to_inner(py))
    }

    /// Convert into the Rust facade's `DetectorConfig`.
    pub(crate) fn to_inner(&self, py: Python<'_>) -> RsDetectorConfig {
        let mut cfg = RsDetectorConfig::default();
        cfg.strategy = self.strategy.borrow(py).to_rs(py);
        cfg.threshold = self.threshold;
        cfg.detection = self.detection.borrow(py).to_rs();
        cfg.multiscale = self.multiscale.borrow(py).to_rs();
        cfg.upscale = self.upscale.borrow(py).to_rs();
        cfg.orientation_method = self.orientation_method;
        cfg.merge_radius = self.merge_radius;
        cfg.uncertainty = self.uncertainty;
        cfg.refiner = self.refiner;
        cfg
    }
}

#[pymethods]
impl DetectorConfig {
    #[new]
    fn py_new(py: Python<'_>) -> PyResult<Self> {
        Self::build(py)
    }

    /// ChESS seeded at half resolution: the fastest level, for squares of
    /// about 14 px and up.
    ///
    /// It finds at least 99% of the corners of synthetic chessboards with
    /// squares of 14 px or more, sharp or under Gaussian blur of σ 1.5 px.
    /// ChArUco boards need larger squares: on real ones it finds 98%, 82%, 5%
    /// and 3% of the corners at squares of 87, 43, 22 and 11 px, so use
    /// `balanced()` for ChArUco squares below about 80 px. The position
    /// error is about 0.014 px RMS per axis on sharp images and 0.025 px under
    /// that blur. The detector scans a quarter of the pixels, plus a small
    /// window around each corner.
    #[classmethod]
    fn fast(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectorConfig::fast())
    }

    /// ChESS at full resolution: the default level, for squares of about 7 px
    /// and up.
    ///
    /// It finds at least 99% of the corners of synthetic chessboards with
    /// squares of 7 px or more, sharp or under Gaussian blur of σ 1.5 px.
    /// ChArUco boards need larger squares: on real ones it finds 99%, 100%,
    /// 82% and 3% of the corners at squares of 87, 43, 22 and 11 px. The
    /// position error is about 0.014 px RMS per axis on sharp images and
    /// 0.025 px under that blur. The detector scans every pixel once.
    #[classmethod]
    fn balanced(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectorConfig::balanced())
    }

    /// ChESS at double resolution: the slowest level, for squares of about
    /// 5 px and up.
    ///
    /// It finds at least 99% of the corners of synthetic chessboards with
    /// squares of 5 px or more, sharp or under Gaussian blur of σ 1.5 px.
    /// ChArUco boards need larger squares: on real ones it finds 96%, 100%,
    /// 100% and 80% of the corners at squares of 87, 43, 22 and 11 px. The
    /// position error is about 0.014 px RMS per axis on sharp images and
    /// 0.035 px under that blur: the extra work finds smaller squares, not
    /// better positions. The detector processes 4 times the pixels of
    /// `balanced()`.
    #[classmethod]
    fn thorough(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectorConfig::thorough())
    }

    /// The ChESS detector alone: single-scale, with no image refiner.
    #[classmethod]
    fn chess(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectorConfig::chess())
    }

    /// Three-level coarse-to-fine ChESS preset without an image refiner.
    ///
    /// Deprecated: use `balanced()`, or `fast()` for chessboards with squares
    /// of 14 px or more. To keep this exact config, use
    /// `chess().with_multiscale(MultiscaleConfig.pyramid_default())`.
    #[classmethod]
    #[pyo3(warn(
        message = "DetectorConfig.chess_multiscale() is deprecated: use DetectorConfig.balanced(), \
                   or DetectorConfig.fast() for chessboards with squares of 14 px or more; \
                   to keep this exact config, use \
                   DetectorConfig.chess().with_multiscale(MultiscaleConfig.pyramid_default())",
        category = PyDeprecationWarning
    ))]
    fn chess_multiscale(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(
            py,
            RsDetectorConfig::chess().with_multiscale(RsMultiscaleConfig::pyramid_default()),
        )
    }

    /// Whole-image Radon detector preset, with the saddle-point refiner at its
    /// default radius.
    #[classmethod]
    fn radon(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectorConfig::radon())
    }

    /// Two-level coarse-to-fine Radon preset, with the saddle-point refiner at
    /// its default radius.
    #[classmethod]
    fn radon_multiscale(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectorConfig::radon_multiscale())
    }

    // ---- chainable builder methods ----

    /// Return a new `DetectorConfig` with the threshold replaced.
    fn with_threshold(&self, py: Python<'_>, threshold: f32) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.threshold = threshold;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the multiscale config replaced.
    fn with_multiscale(&self, py: Python<'_>, multiscale: Py<MultiscaleConfig>) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.multiscale = multiscale;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the upscale config replaced.
    fn with_upscale(&self, py: Python<'_>, upscale: Py<UpscaleConfig>) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.upscale = upscale;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the orientation method replaced.
    fn with_orientation_method(&self, py: Python<'_>, method: OrientationMethod) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.orientation_method = Some(method.into());
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the per-corner orientation fit
    /// skipped. Detection still yields positions and responses, but the
    /// four axis columns of the output array are `NaN`.
    fn without_orientation(&self, py: Python<'_>) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.orientation_method = None;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the merge radius replaced.
    fn with_merge_radius(&self, py: Python<'_>, radius: f32) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.merge_radius = radius;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the position uncertainty (and
    /// its noise level) replaced: `Uncertainty.off()` or
    /// `Uncertainty.propagated(noise_sigma=None)`.
    fn with_uncertainty(&self, py: Python<'_>, uncertainty: Uncertainty) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.uncertainty = uncertainty.to_rs();
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the image refiner replaced:
    /// `ImageRefiner.saddle_point(cfg=None)`. The refiner is independent of
    /// the detector and survives `with_chess` / `with_radon`.
    fn with_refiner(&self, py: Python<'_>, refiner: ImageRefiner) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.refiner = Some(refiner.to_rs());
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with no image refiner: each detector
    /// keeps its own localizer (ChESS center of mass, Radon peak fit).
    fn without_refiner(&self, py: Python<'_>) -> PyResult<Self> {
        let mut cfg = self.clone_inner(py)?;
        cfg.refiner = None;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the ChESS strategy fields updated
    /// from the provided keyword arguments. If the current strategy is Radon,
    /// it is replaced with a default `ChessConfig` before applying kwargs.
    /// Top-level fields (threshold, multiscale, etc.) are preserved.
    ///
    /// Accepted kwargs: `ring`, `center_of_mass` (a `CenterOfMassConfig`),
    /// `on_refiner_reject` (an `OnRefinerReject`).
    /// The shared NMS / clustering knobs are set with `with_detection`.
    #[pyo3(signature = (**kwargs))]
    fn with_chess(&self, py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        const CHESS_FIELDS: &[&str] = &["ring", "center_of_mass", "on_refiner_reject"];

        let mut cfg = self.clone_inner(py)?;

        // Determine the base chess sub-config.
        let base_chess = match cfg.strategy.borrow(py).kind {
            StrategyKind::Chess => cfg.strategy.borrow(py).chess.borrow(py).to_rs(py),
            StrategyKind::Radon => RsChessConfig::default(),
        };
        let mut chess = ChessConfig::from_rs(py, base_chess)?;

        if let Some(kw) = kwargs {
            for key in kw.keys().iter() {
                let key_str: String = key.extract()?;
                if !CHESS_FIELDS.contains(&key_str.as_str()) {
                    return Err(PyTypeError::new_err(format!(
                        "unexpected keyword argument: '{key_str}'"
                    )));
                }
            }
            if let Some(v) = kw.get_item("center_of_mass")? {
                chess.center_of_mass = v.extract::<Py<CenterOfMassConfig>>()?;
            }
            if let Some(v) = kw.get_item("ring")? {
                let ring: ChessRing = v.extract()?;
                chess.ring = ring.into();
            }
            if let Some(v) = kw.get_item("on_refiner_reject")? {
                let policy: OnRefinerReject = v.extract()?;
                chess.on_refiner_reject = policy.into();
            }
        }

        let strategy = DetectionStrategy {
            kind: StrategyKind::Chess,
            chess: Py::new(py, chess)?,
            radon: Py::new(py, RadonConfig::from_rs(RsRadonConfig::default()))?,
        };
        cfg.strategy = Py::new(py, strategy)?;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the Radon strategy fields updated
    /// from the provided keyword arguments. If the current strategy is ChESS,
    /// it is replaced with a default `RadonConfig` before applying kwargs.
    /// Top-level fields (threshold, multiscale, etc.) are preserved. Start
    /// from `DetectorConfig.radon()`, or set `threshold` to a fraction too:
    /// `Detector` rejects a ChESS threshold above 1 under Radon.
    ///
    /// Accepted kwargs: `ray_radius`, `image_upsample`,
    /// `response_blur_radius`, `peak_fit`. The shared NMS / clustering
    /// knobs are set with `with_detection`.
    #[pyo3(signature = (**kwargs))]
    fn with_radon(&self, py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        const RADON_FIELDS: &[&str] = &[
            "ray_radius",
            "image_upsample",
            "response_blur_radius",
            "peak_fit",
        ];

        let mut cfg = self.clone_inner(py)?;

        let base_radon = match cfg.strategy.borrow(py).kind {
            StrategyKind::Radon => cfg.strategy.borrow(py).radon.borrow(py).to_rs(),
            StrategyKind::Chess => RsRadonConfig::default(),
        };
        let mut radon = RadonConfig::from_rs(base_radon);

        if let Some(kw) = kwargs {
            for key in kw.keys().iter() {
                let key_str: String = key.extract()?;
                if !RADON_FIELDS.contains(&key_str.as_str()) {
                    return Err(PyTypeError::new_err(format!(
                        "unexpected keyword argument: '{key_str}'"
                    )));
                }
            }
            if let Some(v) = kw.get_item("ray_radius")? {
                radon.ray_radius = v.extract::<u32>()?;
            }
            if let Some(v) = kw.get_item("image_upsample")? {
                radon.image_upsample = v.extract::<u32>()?;
            }
            if let Some(v) = kw.get_item("response_blur_radius")? {
                radon.response_blur_radius = v.extract::<u32>()?;
            }
            if let Some(v) = kw.get_item("peak_fit")? {
                let pf: PeakFitMode = v.extract()?;
                radon.peak_fit = pf.into();
            }
        }

        let strategy = DetectionStrategy {
            kind: StrategyKind::Radon,
            chess: Py::new(py, ChessConfig::from_rs(py, RsChessConfig::default())?)?,
            radon: Py::new(py, radon)?,
        };
        cfg.strategy = Py::new(py, strategy)?;
        Ok(cfg)
    }

    /// Return a new `DetectorConfig` with the shared detection params
    /// (NMS / clustering thresholds honoured by both strategies) updated
    /// from the provided keyword arguments. Top-level fields and the
    /// active strategy are preserved.
    ///
    /// Accepted kwargs: `nms_radius`, `min_cluster_size`.
    #[pyo3(signature = (**kwargs))]
    fn with_detection(&self, py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        const DETECTION_FIELDS: &[&str] = &["nms_radius", "min_cluster_size"];

        let cfg = self.clone_inner(py)?;
        if let Some(kw) = kwargs {
            for key in kw.keys().iter() {
                let key_str: String = key.extract()?;
                if !DETECTION_FIELDS.contains(&key_str.as_str()) {
                    return Err(PyTypeError::new_err(format!(
                        "unexpected keyword argument: '{key_str}'"
                    )));
                }
            }
            let mut detection = cfg.detection.borrow_mut(py);
            if let Some(v) = kw.get_item("nms_radius")? {
                detection.inner.nms_radius = v.extract::<u32>()?;
            }
            if let Some(v) = kw.get_item("min_cluster_size")? {
                detection.inner.min_cluster_size = v.extract::<u32>()?;
            }
        }
        Ok(cfg)
    }

    // ---- nested wrappers (returned by reference) ----

    #[getter]
    fn strategy(&self, py: Python<'_>) -> Py<DetectionStrategy> {
        self.strategy.clone_ref(py)
    }
    #[setter]
    fn set_strategy(&mut self, v: Py<DetectionStrategy>) {
        self.strategy = v;
    }

    #[getter]
    fn threshold(&self) -> f32 {
        self.threshold
    }
    #[setter]
    fn set_threshold(&mut self, v: f32) {
        self.threshold = v;
    }

    #[getter]
    fn detection(&self, py: Python<'_>) -> Py<DetectionParams> {
        self.detection.clone_ref(py)
    }
    #[setter]
    fn set_detection(&mut self, v: Py<DetectionParams>) {
        self.detection = v;
    }

    #[getter]
    fn multiscale(&self, py: Python<'_>) -> Py<MultiscaleConfig> {
        self.multiscale.clone_ref(py)
    }
    #[setter]
    fn set_multiscale(&mut self, v: Py<MultiscaleConfig>) {
        self.multiscale = v;
    }

    #[getter]
    fn upscale(&self, py: Python<'_>) -> Py<UpscaleConfig> {
        self.upscale.clone_ref(py)
    }
    #[setter]
    fn set_upscale(&mut self, v: Py<UpscaleConfig>) {
        self.upscale = v;
    }

    #[getter]
    fn orientation_method(&self) -> PyResult<Option<OrientationMethod>> {
        self.orientation_method
            .map(OrientationMethod::from_rs)
            .transpose()
    }
    #[setter]
    fn set_orientation_method(&mut self, v: Option<OrientationMethod>) {
        self.orientation_method = v.map(Into::into);
    }

    #[getter]
    fn merge_radius(&self) -> f32 {
        self.merge_radius
    }
    #[setter]
    fn set_merge_radius(&mut self, v: f32) {
        self.merge_radius = v;
    }

    #[getter]
    fn uncertainty(&self) -> PyResult<Uncertainty> {
        Uncertainty::from_rs(self.uncertainty)
    }
    #[setter]
    fn set_uncertainty(&mut self, v: Uncertainty) {
        self.uncertainty = v.to_rs();
    }

    #[getter]
    fn refiner(&self) -> PyResult<Option<ImageRefiner>> {
        self.refiner.map(ImageRefiner::from_rs).transpose()
    }
    #[setter]
    fn set_refiner(&mut self, v: Option<ImageRefiner>) {
        self.refiner = v.map(|r| r.to_rs());
    }

    // ---- serialization ----

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("strategy", self.strategy.borrow(py).to_dict(py)?)?;
        d.set_item("threshold", self.threshold as f64)?;
        d.set_item("detection", self.detection.borrow(py).to_dict(py)?)?;
        d.set_item("multiscale", self.multiscale.borrow(py).to_dict(py)?)?;
        d.set_item("upscale", self.upscale.borrow(py).to_dict(py)?)?;
        // `None` (skip orientation) serialises to a JSON `null`.
        d.set_item(
            "orientation_method",
            self.orientation_method
                .map(OrientationMethod::config_str)
                .transpose()?,
        )?;
        d.set_item("merge_radius", self.merge_radius as f64)?;
        d.set_item(
            "uncertainty",
            Uncertainty::from_rs(self.uncertainty)?.to_dict(py)?,
        )?;
        // `None` (no image refiner) serialises to a JSON `null`.
        d.set_item(
            "refiner",
            self.refiner
                .map(|r| ImageRefiner::from_rs(r)?.to_dict(py))
                .transpose()?,
        )?;
        Ok(d.unbind())
    }

    #[classmethod]
    fn from_dict(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let dict = require_dict(data, "config")?;
        if dict.get_item("noise_sigma")?.is_some() {
            return Err(config_error(
                "noise_sigma moved into uncertainty in 2.0.0: \
                 {\"propagated\": {\"noise\": {\"known\": sigma}}}",
            ));
        }
        reject_unknown_keys(
            &dict,
            &[
                "strategy",
                "threshold",
                "detection",
                "multiscale",
                "upscale",
                "orientation_method",
                "merge_radius",
                "uncertainty",
                "refiner",
            ],
            "config",
        )?;
        let mut cfg = Self::build(py)?;
        if let Some(value) = dict.get_item("strategy")? {
            let cls = py.get_type::<DetectionStrategy>();
            cfg.strategy = Py::new(py, DetectionStrategy::from_dict(&cls, py, &value)?)?;
        }
        if let Some(value) = dict.get_item("threshold")? {
            cfg.threshold = to_f32(&value, "config.threshold")?;
        }
        if let Some(value) = dict.get_item("detection")? {
            let cls = py.get_type::<DetectionParams>();
            cfg.detection = Py::new(py, DetectionParams::from_dict(&cls, &value)?)?;
        }
        if let Some(value) = dict.get_item("multiscale")? {
            let cls = py.get_type::<MultiscaleConfig>();
            cfg.multiscale = Py::new(py, MultiscaleConfig::from_dict(&cls, &value)?)?;
        }
        if let Some(value) = dict.get_item("upscale")? {
            let cls = py.get_type::<UpscaleConfig>();
            cfg.upscale = Py::new(py, UpscaleConfig::from_dict(&cls, &value)?)?;
        }
        // A JSON `null` selects "skip orientation"; a string selects a
        // method; an absent key keeps the default.
        if let Some(value) = dict.get_item("orientation_method")? {
            if value.is_none() {
                cfg.orientation_method = None;
            } else if value.is_instance_of::<PyString>() {
                let s = value.extract::<String>()?;
                cfg.orientation_method =
                    Some(OrientationMethod::parse(&s, "config.orientation_method")?);
            } else {
                return Err(config_error(
                    "config.orientation_method must be a string or null",
                ));
            }
        }
        if let Some(v) = extract_float(&dict, "merge_radius", "config")? {
            cfg.merge_radius = v;
        }
        if let Some(value) = dict.get_item("uncertainty")? {
            let cls = py.get_type::<Uncertainty>();
            cfg.uncertainty = Uncertainty::from_dict(&cls, &value)?.to_rs();
        }
        // A JSON `null` means no image refiner; an absent key keeps the
        // default.
        if let Some(value) = dict.get_item("refiner")? {
            cfg.refiner = if value.is_none() {
                None
            } else {
                let cls = py.get_type::<ImageRefiner>();
                Some(ImageRefiner::from_dict(&cls, &value)?.to_rs())
            };
        }
        Ok(cfg)
    }

    #[pyo3(signature = (*, indent=None, sort_keys=true))]
    fn to_json(&self, py: Python<'_>, indent: Option<i64>, sort_keys: bool) -> PyResult<String> {
        let dict = self.to_dict(py)?;
        json_dumps(py, dict.bind(py), indent, sort_keys)
    }

    #[classmethod]
    fn from_json(cls: &Bound<'_, PyType>, py: Python<'_>, text: &str) -> PyResult<Self> {
        let value = json_loads(py, text)
            .map_err(|e| config_error(format!("failed to parse config JSON: {e}")))?;
        Self::from_dict(cls, py, &value)
    }

    #[classmethod]
    fn from_json_file(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let path_str: String = py
            .import("os")?
            .call_method1("fspath", (path,))?
            .extract()?;
        let text = std::fs::read_to_string(&path_str)
            .map_err(|e| config_error(format!("failed to read config {path_str}: {e}")))?;
        Self::from_json(cls, py, &text)
    }

    #[pyo3(signature = (*, indent=2, sort_keys=true))]
    fn pretty(&self, py: Python<'_>, indent: i64, sort_keys: bool) -> PyResult<String> {
        self.to_json(py, Some(indent), sort_keys)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.pretty(py, 2, true)
    }
    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        self.pretty(py, 2, true)
    }
}
