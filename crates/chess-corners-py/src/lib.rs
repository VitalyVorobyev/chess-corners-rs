//! Native Python bindings for the chess-corners detector.
//!
//! Exposes the facade's [`config::DetectorConfig`] and a [`Detector`] class
//! that reuses the facade's buffers.

mod config;
mod diagnostics;

use ::chess_corners as chess_corners_rs;
use numpy::{
    ndarray::{Array1, Array2},
    IntoPyArray, PyReadonlyArray2,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule, PyTuple, PyType};

use crate::config::{ConfigError, DetectorConfig, SaddlePoint};
use crate::diagnostics::{DetectionReport, SearchReport, SearchedResponse};

/// Run `f` on the pixels, width and height of `image`, a C-contiguous `uint8`
/// array of shape `(H, W)`, without the GIL.
fn with_image<T: Send>(
    image: &Bound<'_, PyAny>,
    f: impl FnOnce(&[u8], u32, u32) -> Result<T, chess_corners_rs::ChessError> + Send,
) -> PyResult<T> {
    let array = image
        .extract::<PyReadonlyArray2<u8>>()
        .map_err(|_| PyTypeError::new_err("image must be a uint8 numpy array of shape (H, W)"))?;
    let view = array.as_array();
    let pixels = view.as_slice().ok_or_else(|| {
        PyValueError::new_err("image must be a C-contiguous uint8 array of shape (H, W)")
    })?;
    let (height, width) = view.dim();
    let width =
        u32::try_from(width).map_err(|_| PyValueError::new_err("image width exceeds u32::MAX"))?;
    let height = u32::try_from(height)
        .map_err(|_| PyValueError::new_err("image height exceeds u32::MAX"))?;
    image
        .py()
        .detach(|| f(pixels, width, height))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Detected chessboard corners with per-corner response and optional axis orientation.
///
/// Built by [`Detector::detect`]. Access coordinates via [`Self::xy`],
/// per-corner response via [`Self::response`], and axis orientations via
/// [`Self::angles`] and [`Self::fit_std_errors`]. Both are
/// `None` when orientation estimation was disabled for the run.
#[pyclass(module = "chess_corners")]
pub struct Detections {
    xy: Py<PyAny>,
    response: Py<PyAny>,
    angles: Option<Py<PyAny>>,
    fit_std_errors: Option<Py<PyAny>>,
}

#[pymethods]
impl Detections {
    /// `(N, 2)` float32 array of corner coordinates `(x, y)` in image pixels.
    #[getter]
    fn xy(&self, py: Python<'_>) -> Py<PyAny> {
        self.xy.clone_ref(py)
    }

    /// `(N,)` float32 array of per-corner response values.
    #[getter]
    fn response(&self, py: Python<'_>) -> Py<PyAny> {
        self.response.clone_ref(py)
    }

    /// `(N, 2)` float32 array of axis angles (radians) when orientation
    /// estimation is enabled, `None` otherwise.
    #[getter]
    fn angles(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.angles.as_ref().map(|a| a.clone_ref(py))
    }

    /// `(N, 2)` float32 array of the residual-based least-squares standard
    /// error of each axis fit, in radians, when orientation estimation is
    /// enabled, `None` otherwise. A fit-quality score for ranking and gating
    /// axes (larger means a less reliable axis), not a calibrated error
    /// bound.
    #[getter]
    fn fit_std_errors(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.fit_std_errors.as_ref().map(|s| s.clone_ref(py))
    }

    /// The inverse of [`Self::__reduce__`].
    #[classmethod]
    fn _from_arrays(
        _cls: &Bound<'_, PyType>,
        xy: Py<PyAny>,
        response: Py<PyAny>,
        angles: Option<Py<PyAny>>,
        fit_std_errors: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            xy,
            response,
            angles,
            fit_std_errors,
        }
    }

    /// For `copy` and `pickle`: what rebuilds the object, and its arguments.
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let fields = ["xy", "response", "angles", "fit_std_errors"];
        let arrays: Vec<_> = fields
            .into_iter()
            .map(|field| slf.getattr(field))
            .collect::<PyResult<_>>()?;
        let build = slf.get_type().getattr("_from_arrays")?;
        Ok((build, PyTuple::new(slf.py(), arrays)?))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.response.bind(py).len()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let orient = if self.angles.is_some() { "on" } else { "off" };
        Ok(format!(
            "Detections(n={}, orientation={orient})",
            self.__len__(py)?
        ))
    }
}

fn build_detections(
    py: Python<'_>,
    mut corners: Vec<chess_corners_rs::CornerDescriptor>,
) -> PyResult<Detections> {
    corners.sort_by(|a, b| {
        b.response
            .total_cmp(&a.response)
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    });

    let n = corners.len();
    // Orientation is a global config: either all corners have axes or none do.
    // Empty result → treat as orientation-on with (0, 2) arrays.
    let orientation_on = n == 0 || corners[0].axes.is_some();

    let mut xy_data = Vec::with_capacity(n * 2);
    let mut resp_data = Vec::with_capacity(n);
    let mut angles_data = if orientation_on {
        Vec::with_capacity(n * 2)
    } else {
        Vec::new()
    };
    let mut std_errors_data = if orientation_on {
        Vec::with_capacity(n * 2)
    } else {
        Vec::new()
    };

    for corner in corners {
        xy_data.push(corner.x);
        xy_data.push(corner.y);
        resp_data.push(corner.response);
        if orientation_on {
            match corner.axes {
                Some(axes) => {
                    angles_data.push(axes[0].angle);
                    angles_data.push(axes[1].angle);
                    std_errors_data.push(axes[0].fit_std_error);
                    std_errors_data.push(axes[1].fit_std_error);
                }
                None => {
                    // Guard: orientation is global so this branch is unreachable
                    // in well-formed output, but NaN is safer than panicking.
                    angles_data.extend_from_slice(&[f32::NAN; 2]);
                    std_errors_data.extend_from_slice(&[f32::NAN; 2]);
                }
            }
        }
    }

    let xy = Array2::from_shape_vec((n, 2), xy_data)
        .map_err(|e| PyValueError::new_err(format!("xy array: {e}")))?
        .into_pyarray(py)
        .into_any()
        .unbind();

    let response = Array1::from_vec(resp_data)
        .into_pyarray(py)
        .into_any()
        .unbind();

    let (angles, fit_std_errors) = if orientation_on {
        let a = Array2::from_shape_vec((n, 2), angles_data)
            .map_err(|e| PyValueError::new_err(format!("angles array: {e}")))?
            .into_pyarray(py)
            .into_any()
            .unbind();
        let s = Array2::from_shape_vec((n, 2), std_errors_data)
            .map_err(|e| PyValueError::new_err(format!("fit_std_errors array: {e}")))?
            .into_pyarray(py)
            .into_any()
            .unbind();
        (Some(a), Some(s))
    } else {
        (None, None)
    };

    Ok(Detections {
        xy,
        response,
        angles,
        fit_std_errors,
    })
}

/// Parse the `roi` argument, `(x0, y0, x1, y1)`.
fn extract_roi(roi: &Bound<'_, PyAny>) -> PyResult<chess_corners_rs::Roi> {
    let bounds: [i64; 4] = roi
        .extract()
        .map_err(|_| PyTypeError::new_err("roi must be four integers (x0, y0, x1, y1)"))?;
    bounds
        .map(usize::try_from)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .ok()
        .and_then(|b| chess_corners_rs::Roi::new(b[0], b[1], b[2], b[3]))
        .ok_or_else(|| {
            let [x0, y0, x1, y1] = bounds;
            PyValueError::new_err(format!(
                "roi must satisfy 0 <= x0 < x1 and 0 <= y0 < y1, got ({x0}, {y0}, {x1}, {y1})"
            ))
        })
}

/// Stateful chessboard-corner detector with reusable scratch buffers.
///
/// Mirrors the Rust [`chess_corners::Detector`]. Build once, then call
/// [`Self::detect`] in a loop to reuse its buffers across frames.
#[pyclass(module = "chess_corners")]
pub struct Detector {
    inner: chess_corners_rs::Detector,
}

/// The error when another thread holds the detector: a detection runs without
/// the GIL.
fn in_use<E>(_: E) -> PyErr {
    PyRuntimeError::new_err(
        "this Detector is in use by another thread; give each thread a Detector of its own",
    )
}

#[pymethods]
impl Detector {
    /// Build a detector; without `cfg`, with the default config. Raises
    /// `ConfigError` (a `ValueError`) if the config is invalid.
    #[new]
    #[pyo3(signature = (cfg=None))]
    fn new(cfg: Option<DetectorConfig>) -> PyResult<Self> {
        let cfg = cfg.map(|cfg| cfg.0).unwrap_or_default();
        chess_corners_rs::Detector::new(cfg)
            .map(|inner| Self { inner })
            .map_err(|e| ConfigError::new_err(e.to_string()))
    }

    /// Detect chessboard corners in `image`. Returns a [`Detections`] object
    /// with named array fields. `image` must be a C-contiguous `uint8` array
    /// of shape `(H, W)`.
    ///
    /// `roi=(x0, y0, x1, y1)`, four integers, searches only that part of the
    /// image: the result has the corners with `x0 <= x < x1` and
    /// `y0 <= y < y1` that the whole image gives, in full-image coordinates.
    /// The part of the ROI outside the image is
    /// ignored. Raises `ValueError` unless `0 <= x0 < x1` and `0 <= y0 < y1`.
    #[pyo3(signature = (image, roi=None))]
    fn detect(
        slf: &Bound<'_, Self>,
        image: &Bound<'_, PyAny>,
        roi: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Detections> {
        let detector = &mut slf.try_borrow_mut().map_err(in_use)?.inner;
        let roi = roi.map(extract_roi).transpose()?;
        let corners = with_image(image, |img, w, h| match roi {
            Some(roi) => detector.detect_u8_roi(img, w, h, roi),
            None => detector.detect_u8(img, w, h),
        })?;
        build_detections(slf.py(), corners)
    }

    /// Return a snapshot of the current detector configuration.
    ///
    /// The returned [`DetectorConfig`] is an independent copy — mutating it
    /// does not affect the live detector. Pass it back to
    /// [`Self::apply_config`] after editing.
    fn config(slf: &Bound<'_, Self>) -> PyResult<DetectorConfig> {
        let detector = slf.try_borrow().map_err(in_use)?;
        Ok(DetectorConfig(*detector.inner.config()))
    }

    /// Replace the detector configuration.
    ///
    /// Equivalent to `Detector(cfg)` but keeps the buffers. `None` is the
    /// default config. Raises `ConfigError` (a `ValueError`) if the config is
    /// invalid; the detector then keeps its current one.
    #[pyo3(signature = (cfg))]
    fn apply_config(slf: &Bound<'_, Self>, cfg: Option<DetectorConfig>) -> PyResult<()> {
        slf.try_borrow_mut()
            .map_err(in_use)?
            .inner
            .set_config(cfg.map(|cfg| cfg.0).unwrap_or_default())
            .map_err(|e| ConfigError::new_err(e.to_string()))
    }

    /// Detect corners in `image` and return a [`DetectionReport`]: how many
    /// candidates there were, and how many each stage dropped.
    fn detection_report(
        slf: &Bound<'_, Self>,
        image: &Bound<'_, PyAny>,
    ) -> PyResult<DetectionReport> {
        let detector = &slf.try_borrow().map_err(in_use)?.inner;
        with_image(image, |img, w, h| {
            detector.diagnostics().report_u8(img, w, h)
        })
        .map(DetectionReport)
    }

    /// The response map the detector searches in `image`, as a
    /// [`SearchedResponse`].
    fn response_map(slf: &Bound<'_, Self>, image: &Bound<'_, PyAny>) -> PyResult<SearchedResponse> {
        let detector = &slf.try_borrow().map_err(in_use)?.inner;
        let response = with_image(image, |img, w, h| {
            detector.diagnostics().response_map_u8(img, w, h)
        })?;
        Ok(SearchedResponse::new(slf.py(), response))
    }
}

#[pymodule(name = "_native")]
fn native_module(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("ConfigError", py.get_type::<ConfigError>())?;

    m.add_class::<Detections>()?;
    m.add_class::<DetectionReport>()?;
    m.add_class::<SearchReport>()?;
    m.add_class::<SearchedResponse>()?;
    m.add_class::<SaddlePoint>()?;
    m.add_class::<DetectorConfig>()?;
    m.add_class::<Detector>()?;

    Ok(())
}
