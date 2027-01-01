//! PyO3 wrappers for `ChessConfig`, `DetectionParams` and `DetectionStrategy`.

// The settings that become constants keep working until 3.0.
#![allow(deprecated)]

use chess_corners::{
    ChessConfig as RsChessConfig, ChessRing as RsChessRing, DetectionParams as RsDetectionParams,
    DetectionStrategy as RsDetectionStrategy, OnRefinerReject as RsOnRefinerReject,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};

use super::deprecated::{warn, warn_ring, warn_unless_constant};
use super::parse::{
    config_error, extract_int, extract_string, json_dumps, json_loads, reject_unknown_keys,
    removed_note, require_dict, unknown_variant, ChessRing, OnRefinerReject,
};
use super::refiners::{warn_center_of_mass, CenterOfMassConfig};

// ---------------------------------------------------------------------------
// ChessConfig
// ---------------------------------------------------------------------------

#[pyclass(module = "chess_corners")]
pub struct ChessConfig {
    pub(crate) ring: RsChessRing,
    pub(crate) center_of_mass: Py<CenterOfMassConfig>,
    pub(crate) on_refiner_reject: RsOnRefinerReject,
}

impl ChessConfig {
    pub(crate) fn from_rs(py: Python<'_>, v: RsChessConfig) -> PyResult<Self> {
        Ok(Self {
            ring: v.ring,
            center_of_mass: Py::new(
                py,
                CenterOfMassConfig {
                    inner: v.center_of_mass,
                },
            )?,
            on_refiner_reject: v.on_refiner_reject,
        })
    }

    pub(crate) fn to_rs(&self, py: Python<'_>) -> RsChessConfig {
        let mut cfg = RsChessConfig::default();
        cfg.ring = self.ring;
        cfg.center_of_mass = self.center_of_mass.borrow(py).inner;
        cfg.on_refiner_reject = self.on_refiner_reject;
        cfg
    }
}

#[pymethods]
impl ChessConfig {
    #[new]
    fn py_new(py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsChessConfig::default())
    }

    /// Deprecated, like `center_of_mass`: using it raises a
    /// `DeprecationWarning`.
    #[getter]
    fn ring(&self, py: Python<'_>) -> PyResult<ChessRing> {
        warn_ring(py)?;
        ChessRing::from_rs(self.ring)
    }
    #[setter]
    fn set_ring(&mut self, py: Python<'_>, v: ChessRing) -> PyResult<()> {
        warn_ring(py)?;
        self.ring = v.into();
        Ok(())
    }

    #[getter]
    fn center_of_mass(&self, py: Python<'_>) -> PyResult<Py<CenterOfMassConfig>> {
        warn_center_of_mass(py)?;
        Ok(self.center_of_mass.clone_ref(py))
    }
    #[setter]
    fn set_center_of_mass(&mut self, py: Python<'_>, v: Py<CenterOfMassConfig>) -> PyResult<()> {
        warn_center_of_mass(py)?;
        self.center_of_mass = v;
        Ok(())
    }

    #[getter]
    fn on_refiner_reject(&self) -> PyResult<OnRefinerReject> {
        OnRefinerReject::from_rs(self.on_refiner_reject)
    }
    #[setter]
    fn set_on_refiner_reject(&mut self, v: OnRefinerReject) {
        self.on_refiner_reject = v.into();
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("ring", ChessRing::config_str(self.ring)?)?;
        d.set_item(
            "center_of_mass",
            self.center_of_mass.borrow(py).to_dict(py)?,
        )?;
        // The default is an absent key, as the Rust serializer writes it.
        if self.on_refiner_reject != RsOnRefinerReject::Drop {
            d.set_item(
                "on_refiner_reject",
                OnRefinerReject::config_str(self.on_refiner_reject)?,
            )?;
        }
        Ok(d.unbind())
    }

    #[classmethod]
    fn from_dict(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let dict = require_dict(data, "chess")?;
        reject_unknown_keys(
            &dict,
            &["ring", "center_of_mass", "on_refiner_reject"],
            "chess",
        )?;
        let mut cfg = Self::from_rs(py, RsChessConfig::default())?;
        if let Some(s) = extract_string(&dict, "ring", "chess")? {
            cfg.ring = ChessRing::parse(&s, "chess.ring")?;
            if cfg.ring != RsChessRing::default() {
                warn_ring(py)?;
            }
        }
        if let Some(value) = dict.get_item("center_of_mass")? {
            let cls = py.get_type::<CenterOfMassConfig>();
            cfg.center_of_mass = Py::new(py, CenterOfMassConfig::from_dict(&cls, &value)?)?;
        }
        if let Some(s) = extract_string(&dict, "on_refiner_reject", "chess")? {
            cfg.on_refiner_reject = OnRefinerReject::parse(&s, "chess.on_refiner_reject")?;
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

// ---------------------------------------------------------------------------
// DetectionParams (NMS / clustering knobs)
// ---------------------------------------------------------------------------

/// Non-maximum-suppression and peak-clustering thresholds. Deprecated: 3.0 fixes both at 2.
/// Creating one and `DetectorConfig.detection` raise a `DeprecationWarning`.
#[pyclass(module = "chess_corners")]
pub struct DetectionParams {
    pub(crate) inner: RsDetectionParams,
}

/// 3.0 fixes both parameters at the value the presets have.
pub(crate) fn warn_detection(py: Python<'_>) -> PyResult<()> {
    let fixed = RsDetectionParams::default();
    warn(
        py,
        &format!(
            "detection is deprecated: 3.0 fixes nms_radius at {} and min_cluster_size at {}; where \
             another value finds more corners on real images, it adds false ones, or another \
             preset finds more",
            fixed.nms_radius, fixed.min_cluster_size
        ),
    )
}

impl DetectionParams {
    pub(crate) fn from_rs(v: RsDetectionParams) -> Self {
        Self { inner: v }
    }

    pub(crate) fn to_rs(&self) -> RsDetectionParams {
        self.inner
    }
}

#[pymethods]
impl DetectionParams {
    #[new]
    fn py_new(py: Python<'_>) -> PyResult<Self> {
        warn_detection(py)?;
        Ok(Self::from_rs(RsDetectionParams::default()))
    }

    #[getter]
    fn nms_radius(&self) -> u32 {
        self.inner.nms_radius
    }
    #[setter]
    fn set_nms_radius(&mut self, v: u32) {
        self.inner.nms_radius = v;
    }

    #[getter]
    fn min_cluster_size(&self) -> u32 {
        self.inner.min_cluster_size
    }
    #[setter]
    fn set_min_cluster_size(&mut self, v: u32) {
        self.inner.min_cluster_size = v;
    }

    pub(crate) fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("nms_radius", self.inner.nms_radius)?;
        d.set_item("min_cluster_size", self.inner.min_cluster_size)?;
        Ok(d.unbind())
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dict = require_dict(data, "detection")?;
        reject_unknown_keys(&dict, &["nms_radius", "min_cluster_size"], "detection")?;
        let fixed = RsDetectionParams::default();
        let mut cfg = Self::from_rs(fixed);
        if let Some(v) = extract_int(&dict, "nms_radius", "detection")? {
            cfg.inner.nms_radius = v;
        }
        if let Some(v) = extract_int(&dict, "min_cluster_size", "detection")? {
            cfg.inner.min_cluster_size = v;
        }
        let (py, own) = (data.py(), cfg.inner);
        warn_unless_constant(py, "nms_radius", own.nms_radius, fixed.nms_radius)?;
        warn_unless_constant(
            py,
            "min_cluster_size",
            own.min_cluster_size,
            fixed.min_cluster_size,
        )?;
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
        Self::from_dict(cls, &value)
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

// ---------------------------------------------------------------------------
// DetectionStrategy (variant-tagged wrapper).
// ---------------------------------------------------------------------------

/// The detector and its own settings: `chess(ChessConfig)`.
#[pyclass(module = "chess_corners")]
pub struct DetectionStrategy {
    pub(crate) chess: Py<ChessConfig>,
}

impl DetectionStrategy {
    pub(crate) fn from_rs(py: Python<'_>, v: RsDetectionStrategy) -> PyResult<Self> {
        match v {
            RsDetectionStrategy::Chess(c) => Ok(Self {
                chess: Py::new(py, ChessConfig::from_rs(py, c)?)?,
            }),
            other => Err(unknown_variant("DetectionStrategy", &other)),
        }
    }

    pub(crate) fn to_rs(&self, py: Python<'_>) -> RsDetectionStrategy {
        RsDetectionStrategy::Chess(self.chess.borrow(py).to_rs(py))
    }
}

#[pymethods]
impl DetectionStrategy {
    /// ChESS with its default settings.
    #[new]
    fn py_new(py: Python<'_>) -> PyResult<Self> {
        Self::from_rs(py, RsDetectionStrategy::default())
    }

    /// ChESS with the given [`ChessConfig`].
    #[classmethod]
    fn from_chess(_cls: &Bound<'_, PyType>, strategy: Py<ChessConfig>) -> Self {
        Self { chess: strategy }
    }

    /// Variant tag: `"chess"`.
    #[getter]
    fn kind(&self) -> &'static str {
        "chess"
    }

    /// The carried `ChessConfig`.
    #[getter]
    fn chess(&self, py: Python<'_>) -> Py<ChessConfig> {
        self.chess.clone_ref(py)
    }

    pub(crate) fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("chess", self.chess.borrow(py).to_dict(py)?)?;
        Ok(d.unbind())
    }

    #[classmethod]
    pub(crate) fn from_dict(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        if let Ok(name) = data.extract::<String>() {
            if let Some(note) = removed_note("strategy", &name) {
                return Err(config_error(note));
            }
        }
        let dict = require_dict(data, "strategy")?;
        reject_unknown_keys(&dict, &["chess"], "strategy")?;
        let value = dict
            .get_item("chess")?
            .ok_or_else(|| config_error("strategy must have the key chess"))?;
        let cls = py.get_type::<ChessConfig>();
        Ok(Self {
            chess: Py::new(py, ChessConfig::from_dict(&cls, py, &value)?)?,
        })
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
