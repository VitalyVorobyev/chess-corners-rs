//! The detector configuration as Python objects.

use chess_corners as rs;
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use pyo3::IntoPyObjectExt;

create_exception!(_native, ConfigError, PyValueError);

/// A Python enum with the variants of a Rust one.
///
/// A Rust variant missing from the list (the library is newer than these
/// bindings) is an error, never another variant.
macro_rules! py_enum {
    (
        $(#[$attr:meta])*
        $name:ident { $($variant:ident = $py_name:literal),+ $(,)? }
    ) => {
        $(#[$attr])*
        #[pyclass(eq, hash, frozen, module = "chess_corners", from_py_object)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $(
                #[pyo3(name = $py_name)]
                $variant,
            )+
        }

        impl From<$name> for rs::$name {
            fn from(value: $name) -> Self {
                match value {
                    $($name::$variant => Self::$variant,)+
                }
            }
        }

        impl TryFrom<rs::$name> for $name {
            type Error = PyErr;

            fn try_from(value: rs::$name) -> PyResult<Self> {
                #[allow(unreachable_patterns, reason = "the Rust enum is non-exhaustive")]
                match value {
                    $(rs::$name::$variant => Ok(Self::$variant),)+
                    other => Err(unknown_variant(&other)),
                }
            }
        }
    };
}

fn unknown_variant(value: &dyn std::fmt::Debug) -> PyErr {
    PyRuntimeError::new_err(format!(
        "{value:?} is not known to these chess_corners bindings"
    ))
}

py_enum!(
    /// Resolution at which corners are searched, relative to the image.
    SearchScale {
        Half = "HALF",
        Full = "FULL",
        Double = "DOUBLE",
        Triple = "TRIPLE",
        Quadruple = "QUADRUPLE",
    }
);

py_enum!(
    /// What happens to a corner the image refiner rejects or does not converge
    /// on.
    OnReject {
        Drop = "DROP",
        KeepCenterOfMass = "KEEP_CENTER_OF_MASS",
    }
);

py_enum!(
    /// How the directions of the two grid axes are fitted at each corner.
    OrientationMethod {
        RingFit = "RING_FIT",
        DiskFit = "DISK_FIT",
    }
);

/// The saddle-point refiner, an immutable value.
#[pyclass(eq, hash, frozen, get_all, module = "chess_corners", from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SaddlePoint {
    radius: i32,
    on_reject: OnReject,
}

#[pymethods]
impl SaddlePoint {
    #[new]
    #[pyo3(signature = (radius, on_reject=OnReject::Drop))]
    fn new(radius: i32, on_reject: OnReject) -> Self {
        Self { radius, on_reject }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let on_reject = repr(py, self.on_reject)?;
        Ok(format!(
            "SaddlePoint(radius={}, on_reject={on_reject})",
            self.radius
        ))
    }
}

impl From<SaddlePoint> for rs::ImageRefiner {
    fn from(refiner: SaddlePoint) -> Self {
        rs::SaddlePoint::new(refiner.radius)
            .with_on_reject(refiner.on_reject.into())
            .into()
    }
}

impl TryFrom<rs::ImageRefiner> for SaddlePoint {
    type Error = PyErr;

    fn try_from(refiner: rs::ImageRefiner) -> PyResult<Self> {
        match refiner {
            rs::ImageRefiner::SaddlePoint(refiner) => Ok(Self {
                radius: refiner.radius,
                on_reject: refiner.on_reject.try_into()?,
            }),
            other => Err(unknown_variant(&other)),
        }
    }
}

/// `repr()` of a value.
fn repr<'py>(py: Python<'py>, value: impl IntoPyObjectExt<'py>) -> PyResult<String> {
    value.into_bound_py_any(py)?.repr()?.extract()
}

/// A field of the default config, for the signature of the constructor.
fn default<T>(field: fn(&DetectorConfig) -> PyResult<T>) -> T {
    field(&DetectorConfig(rs::DetectorConfig::default()))
        .expect("the bindings know the variants of the default config")
}

/// What to detect, and how.
#[pyclass(eq, module = "chess_corners", from_py_object)]
#[derive(Clone, PartialEq)]
pub struct DetectorConfig(pub(crate) rs::DetectorConfig);

impl DetectorConfig {
    fn parse(json: &str) -> PyResult<Self> {
        serde_json::from_str(json)
            .map(Self)
            .map_err(|e| ConfigError::new_err(e.to_string()))
    }
}

#[pymethods]
impl DetectorConfig {
    #[new]
    #[pyo3(signature = (
        *,
        threshold=default(|cfg| Ok(cfg.threshold())),
        scale=default(DetectorConfig::scale),
        refiner=default(DetectorConfig::refiner),
        orientation=default(DetectorConfig::orientation),
    ))]
    fn new(
        threshold: f32,
        scale: SearchScale,
        refiner: Option<SaddlePoint>,
        orientation: Option<OrientationMethod>,
    ) -> Self {
        let mut cfg = Self(rs::DetectorConfig::default());
        cfg.set_threshold(threshold);
        cfg.set_scale(scale);
        cfg.set_refiner(refiner);
        cfg.set_orientation(orientation);
        cfg
    }

    #[classmethod]
    fn fast(_cls: &Bound<'_, PyType>) -> Self {
        Self(rs::DetectorConfig::fast())
    }

    #[classmethod]
    fn balanced(_cls: &Bound<'_, PyType>) -> Self {
        Self(rs::DetectorConfig::balanced())
    }

    #[classmethod]
    fn thorough(_cls: &Bound<'_, PyType>) -> Self {
        Self(rs::DetectorConfig::thorough())
    }

    #[getter]
    fn threshold(&self) -> f32 {
        self.0.threshold
    }

    #[setter]
    fn set_threshold(&mut self, threshold: f32) {
        self.0.threshold = threshold;
    }

    #[getter]
    fn scale(&self) -> PyResult<SearchScale> {
        self.0.scale.try_into()
    }

    #[setter]
    fn set_scale(&mut self, scale: SearchScale) {
        self.0.scale = scale.into();
    }

    #[getter]
    fn refiner(&self) -> PyResult<Option<SaddlePoint>> {
        self.0.refiner.map(TryInto::try_into).transpose()
    }

    #[setter]
    fn set_refiner(&mut self, refiner: Option<SaddlePoint>) {
        self.0.refiner = refiner.map(Into::into);
    }

    #[getter]
    fn orientation(&self) -> PyResult<Option<OrientationMethod>> {
        self.0.orientation.map(TryInto::try_into).transpose()
    }

    #[setter]
    fn set_orientation(&mut self, orientation: Option<OrientationMethod>) {
        self.0.orientation = orientation.map(Into::into);
    }

    fn with_threshold(&self, threshold: f32) -> Self {
        Self(self.0.with_threshold(threshold))
    }

    fn with_scale(&self, scale: SearchScale) -> Self {
        Self(self.0.with_scale(scale.into()))
    }

    fn with_refiner(&self, refiner: SaddlePoint) -> Self {
        Self(self.0.with_refiner(refiner))
    }

    fn without_refiner(&self) -> Self {
        Self(self.0.without_refiner())
    }

    fn with_orientation(&self, method: OrientationMethod) -> Self {
        Self(self.0.with_orientation(method.into()))
    }

    fn without_orientation(&self) -> Self {
        Self(self.0.without_orientation())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let json =
            serde_json::to_string(&self.0).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        py.import("json")?.call_method1("loads", (json,))
    }

    #[classmethod]
    fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyDict>) -> PyResult<Self> {
        let json = data.py().import("json")?.call_method1("dumps", (data,))?;
        Self::parse(json.extract()?)
    }

    #[pyo3(signature = (*, indent=None, sort_keys=true))]
    fn to_json<'py>(
        &self,
        py: Python<'py>,
        indent: Option<usize>,
        sort_keys: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = PyDict::new(py);
        options.set_item("indent", indent)?;
        options.set_item("sort_keys", sort_keys)?;
        py.import("json")?
            .call_method("dumps", (self.to_dict(py)?,), Some(&options))
    }

    #[classmethod]
    fn from_json(_cls: &Bound<'_, PyType>, text: &str) -> PyResult<Self> {
        Self::parse(text)
    }

    #[classmethod]
    fn from_json_file(_cls: &Bound<'_, PyType>, path: std::path::PathBuf) -> PyResult<Self> {
        let text = std::fs::read_to_string(&path).map_err(|e| {
            ConfigError::new_err(format!("failed to read config {}: {e}", path.display()))
        })?;
        Self::parse(&text)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "DetectorConfig(threshold={}, scale={}, refiner={}, orientation={})",
            repr(py, self.threshold())?,
            repr(py, self.scale()?)?,
            repr(py, self.refiner()?)?,
            repr(py, self.orientation()?)?,
        ))
    }
}
