//! The detector configuration as Python objects.

use chess_corners as rs;
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};
use pyo3::{Borrowed, IntoPyObjectExt};
use std::fmt::Debug;

create_exception!(chess_corners, ConfigError, PyValueError);

/// A Rust enum with a Python counterpart: an `enum.Enum` in `chess_corners`
/// whose values are the names of the variants in JSON.
pub(crate) trait PyEnum: Copy + PartialEq + Debug + Send + Sync + 'static {
    /// The name of the Python class.
    const NAME: &'static str;

    /// Holds every member of the class with its variant, from the first use on.
    fn cache() -> &'static PyOnceLock<Vec<(Py<PyAny>, Self)>>;

    fn from_json_name(name: String) -> serde_json::Result<Self>;

    fn members(py: Python<'_>) -> PyResult<&'static [(Py<PyAny>, Self)]> {
        let members = Self::cache().get_or_try_init(py, || {
            let class = py.import("chess_corners")?.getattr(Self::NAME)?;
            let member = |member: PyResult<Bound<'_, PyAny>>| {
                let member = member?;
                let value = Self::from_json_name(member.getattr("value")?.extract()?)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok((member.unbind(), value))
            };
            class.try_iter()?.map(member).collect::<PyResult<_>>()
        })?;
        Ok(members)
    }
}

macro_rules! py_enum {
    ($name:ident) => {
        impl PyEnum for rs::$name {
            const NAME: &'static str = stringify!($name);

            fn cache() -> &'static PyOnceLock<Vec<(Py<PyAny>, Self)>> {
                static CACHE: PyOnceLock<Vec<(Py<PyAny>, rs::$name)>> = PyOnceLock::new();
                &CACHE
            }

            fn from_json_name(name: String) -> serde_json::Result<Self> {
                serde_json::from_value(name.into())
            }
        }
    };
}

py_enum!(SearchScale);
py_enum!(OnReject);
py_enum!(OrientationMethod);

/// A value that is a member of an enum in Python.
#[derive(Clone, Copy)]
pub(crate) struct Member<T>(T);

impl<'py, T: PyEnum> FromPyObject<'_, 'py> for Member<T> {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let members = T::members(object.py())?;
        match members.iter().find(|(member, _)| object.is(member)) {
            Some(&(_, value)) => Ok(Self(value)),
            None => Err(PyTypeError::new_err(format!(
                "expected a member of {}, got {}",
                T::NAME,
                object.repr()?
            ))),
        }
    }
}

impl<'py, T: PyEnum> IntoPyObject<'py> for Member<T> {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        let mut members = T::members(py)?.iter();
        match members.find(|(_, value)| *value == self.0) {
            Some((member, _)) => Ok(member.bind(py).clone()),
            None => Err(unknown_variant(&self.0)),
        }
    }
}

/// The library is newer than these bindings.
fn unknown_variant(value: &dyn Debug) -> PyErr {
    PyRuntimeError::new_err(format!(
        "{value:?} is not known to these chess_corners bindings"
    ))
}

/// The saddle-point refiner, an immutable value.
#[pyclass(eq, hash, frozen, module = "chess_corners", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SaddlePoint(rs::SaddlePoint);

#[pymethods]
impl SaddlePoint {
    #[new]
    #[pyo3(signature = (radius, on_reject=Member(rs::OnReject::default())))]
    fn new(radius: i32, on_reject: Member<rs::OnReject>) -> Self {
        Self(rs::SaddlePoint::new(radius).with_on_reject(on_reject.0))
    }

    #[getter]
    fn radius(&self) -> i32 {
        self.0.radius
    }

    #[getter]
    fn on_reject(&self) -> Member<rs::OnReject> {
        Member(self.0.on_reject)
    }

    /// The arguments of the constructor, for `copy` and `pickle`.
    fn __getnewargs__(&self) -> (i32, Member<rs::OnReject>) {
        (self.radius(), self.on_reject())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "SaddlePoint(radius={}, on_reject={})",
            self.radius(),
            text(py, self.on_reject())?
        ))
    }
}

/// `str()` of a value: of an enum member it is the name that Python code uses.
fn text<'py>(py: Python<'py>, value: impl IntoPyObjectExt<'py>) -> PyResult<String> {
    value.into_bound_py_any(py)?.str()?.extract()
}

/// The refiner of the default config, for the signature of the constructor.
fn default_refiner() -> Option<SaddlePoint> {
    let refiner = DetectorConfig(rs::DetectorConfig::default()).refiner();
    refiner.expect("the bindings know the refiner of the default config")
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
        threshold=rs::DetectorConfig::default().threshold,
        scale=Member(rs::DetectorConfig::default().scale),
        refiner=default_refiner(),
        orientation=rs::DetectorConfig::default().orientation.map(Member),
    ))]
    fn new(
        threshold: f32,
        scale: Member<rs::SearchScale>,
        refiner: Option<SaddlePoint>,
        orientation: Option<Member<rs::OrientationMethod>>,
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
    fn scale(&self) -> Member<rs::SearchScale> {
        Member(self.0.scale)
    }

    #[setter]
    fn set_scale(&mut self, scale: Member<rs::SearchScale>) {
        self.0.scale = scale.0;
    }

    #[getter]
    fn refiner(&self) -> PyResult<Option<SaddlePoint>> {
        match self.0.refiner {
            None => Ok(None),
            Some(rs::ImageRefiner::SaddlePoint(refiner)) => Ok(Some(SaddlePoint(refiner))),
            Some(other) => Err(unknown_variant(&other)),
        }
    }

    #[setter]
    fn set_refiner(&mut self, refiner: Option<SaddlePoint>) {
        self.0.refiner = refiner.map(|refiner| refiner.0.into());
    }

    #[getter]
    fn orientation(&self) -> Option<Member<rs::OrientationMethod>> {
        self.0.orientation.map(Member)
    }

    #[setter]
    fn set_orientation(&mut self, orientation: Option<Member<rs::OrientationMethod>>) {
        self.0.orientation = orientation.map(|method| method.0);
    }

    fn with_threshold(&self, threshold: f32) -> Self {
        Self(self.0.with_threshold(threshold))
    }

    fn with_scale(&self, scale: Member<rs::SearchScale>) -> Self {
        Self(self.0.with_scale(scale.0))
    }

    fn with_refiner(&self, refiner: SaddlePoint) -> Self {
        Self(self.0.with_refiner(refiner.0))
    }

    fn without_refiner(&self) -> Self {
        Self(self.0.without_refiner())
    }

    fn with_orientation(&self, method: Member<rs::OrientationMethod>) -> Self {
        Self(self.0.with_orientation(method.0))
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

    /// The arguments of the constructor, for `copy` and `pickle`.
    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<((), Bound<'py, PyDict>)> {
        let fields = PyDict::new(py);
        fields.set_item("threshold", self.threshold())?;
        fields.set_item("scale", self.scale())?;
        fields.set_item("refiner", self.refiner()?)?;
        fields.set_item("orientation", self.orientation())?;
        Ok(((), fields))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "DetectorConfig(threshold={}, scale={}, refiner={}, orientation={})",
            text(py, self.threshold())?,
            text(py, self.scale())?,
            text(py, self.refiner()?)?,
            text(py, self.orientation())?,
        ))
    }
}
