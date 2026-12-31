//! The diagnostics of [`crate::Detector`] as Python objects.

use chess_corners::diagnostics as rs;
use numpy::{ndarray::Array2, IntoPyArray, PyArray2};
use pyo3::prelude::*;

use crate::config::deprecated::warn;

fn warn_radon_count(py: Python<'_>, name: &str) -> PyResult<()> {
    warn(
        py,
        &format!("{name} is deprecated: only the deprecated Radon detector counts it"),
    )
}

/// What one detection did, stage by stage. `print()` it.
#[pyclass(module = "chess_corners", frozen)]
pub struct DetectionReport(pub(crate) rs::DetectionReport);

#[pymethods]
impl DetectionReport {
    #[getter]
    fn search(&self) -> SearchReport {
        SearchReport(self.0.search)
    }

    #[getter]
    fn window_search(&self) -> Option<SearchReport> {
        self.0.window_search.map(SearchReport)
    }

    #[getter]
    fn merged_duplicates(&self) -> usize {
        self.0.merged_duplicates
    }

    #[getter]
    fn corners(&self) -> usize {
        self.0.corners
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "DetectionReport(corners={}, candidates={})",
            self.0.corners, self.0.search.candidates
        )
    }
}

/// One search for corners in a response map.
#[pyclass(module = "chess_corners", frozen)]
pub struct SearchReport(rs::SearchReport);

#[pymethods]
impl SearchReport {
    #[getter]
    fn width(&self) -> usize {
        self.0.width
    }

    #[getter]
    fn height(&self) -> usize {
        self.0.height
    }

    #[getter]
    fn scale(&self) -> f32 {
        self.0.scale
    }

    #[getter]
    fn strongest_response(&self) -> f32 {
        self.0.strongest_response
    }

    #[getter]
    fn threshold(&self) -> f32 {
        self.0.threshold
    }

    #[getter]
    fn candidates(&self) -> usize {
        self.0.candidates
    }

    #[getter]
    fn removed_isolated(&self) -> usize {
        self.0.removed_isolated
    }

    /// Deprecated: only the Radon detector counts it. Reading it raises a
    /// `DeprecationWarning`.
    #[getter]
    #[allow(deprecated)]
    fn removed_not_saddle(&self, py: Python<'_>) -> PyResult<usize> {
        warn_radon_count(py, "removed_not_saddle")?;
        Ok(self.0.removed_not_saddle)
    }

    #[getter]
    fn removed_by_refiner(&self) -> usize {
        self.0.removed_by_refiner
    }

    /// Deprecated: only the Radon detector counts it. Reading it raises a
    /// `DeprecationWarning`.
    #[getter]
    #[allow(deprecated)]
    fn removed_below_frame_threshold(&self, py: Python<'_>) -> PyResult<usize> {
        warn_radon_count(py, "removed_below_frame_threshold")?;
        Ok(self.0.removed_below_frame_threshold)
    }

    #[getter]
    fn found(&self) -> usize {
        self.0.found
    }

    #[getter]
    fn at_fallback_position(&self) -> usize {
        self.0.at_fallback_position
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SearchReport(found={}, candidates={}, strongest_response={:.1}, threshold={:.1})",
            self.0.found, self.0.candidates, self.0.strongest_response, self.0.threshold
        )
    }
}

/// The response map a detector searches, and where its pixels lie on the
/// input image.
#[pyclass(module = "chess_corners", frozen)]
pub struct SearchedResponse {
    map: Py<PyArray2<f32>>,
    scale: f32,
    origin: f32,
}

impl SearchedResponse {
    pub(crate) fn new(py: Python<'_>, response: rs::SearchedResponse) -> Self {
        Self {
            map: to_array(&response.map).into_pyarray(py).unbind(),
            scale: response.scale,
            origin: response.origin,
        }
    }
}

#[pymethods]
impl SearchedResponse {
    #[getter]
    fn map(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.map.clone_ref(py)
    }

    #[getter]
    fn scale(&self) -> f32 {
        self.scale
    }

    #[getter]
    fn origin(&self) -> f32 {
        self.origin
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let (height, width): (usize, usize) = self.map.bind(py).getattr("shape")?.extract()?;
        Ok(format!(
            "SearchedResponse(map={height}x{width}, scale={}, origin={})",
            self.scale, self.origin
        ))
    }
}

/// `map` as a `(height, width)` array.
pub(crate) fn to_array(map: &rs::ResponseMap) -> Array2<f32> {
    Array2::from_shape_vec((map.height(), map.width()), map.data().to_vec())
        .expect("a response map holds width * height values")
}
